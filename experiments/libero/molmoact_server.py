"""
molmoact_server.py

A minimal HTTP server that serves the LIBERO MolmoAct policy used in `run_libero_eval_vllm.py`.

It exposes two endpoints:

1. `/act` - Single inference endpoint:
    - **Input JSON**:
        {
            "observation": {
                "full_image": <H x W x 3 uint8 image as nested lists>,
                "wrist_image": <H x W x 3 uint8 image as nested lists>,
                "state": <1D list of floats>   # not used by MolmoAct, but kept for API symmetry
            },
            "task_description": "<string natural-language instruction>"
        }
    - **Output JSON**:
        {
            "actions": <list of 1D lists, each length == 7>,  # Action chunk (can be multiple actions)
            "agentview": <H x W x 3 uint8 image as nested lists>
        }

2. `/act_batch` - Batch inference endpoint:
    - **Input JSON**:
        {
            "observations": [
                {
                    "full_image": <H x W x 3 uint8 image as nested lists>,
                    "wrist_image": <H x W x 3 uint8 image as nested lists>,
                    "state": <1D list of floats>
                },
                ...
            ],
            "task_descriptions": [
                "<string natural-language instruction>",
                ...
            ]
        }
    - **Output JSON**:
        {
            "results": [
                {
                    "actions": <list of 1D lists, each length == 7>,
                    "agentview": <H x W x 3 uint8 image as nested lists>
                },
                ...
            ],
            "errors": [<error messages for failed items, if any>]
        }

This mirrors how `run_libero_eval_vllm.py` constructs observations and calls the model,
including action post-processing (gripper normalization and sign inversion).

Usage:
    # Install server deps (if not already installed)
    #   pip install fastapi uvicorn
    #
    # Then run:
    #   python experiments/libero/molmoact_server.py \
    #       --checkpoint <CHECKPOINT_PATH> \
    #       --task_suite_name libero_spatial \
    #       --host 0.0.0.0 \
    #       --port 8000
    #
    # Query example (Python):
    #   import requests, numpy as np
    #   obs = {
    #       "full_image": np.zeros((256, 256, 3), dtype=np.uint8).tolist(),
    #       "wrist_image": np.zeros((256, 256, 3), dtype=np.uint8).tolist(),
    #       "state": [0.0] * 13,
    #   }
    #   payload = {
    #       "observation": obs,
    #       "task_description": "put the tomato on the plate",
    #   }
    #   resp = requests.post("http://127.0.0.1:8000/act", json=payload)
    #   action = resp.json()["action"]
    #
    # Batch query example (Python):
    #   batch_payload = {
    #       "observations": [obs1, obs2, obs3],
    #       "task_descriptions": [
    #           "pick up the red block",
    #           "move the cup to the right",
    #           "rotate 30 degrees"
    #       ]
    #   }
    #   resp = requests.post("http://127.0.0.1:8000/act_batch", json=batch_payload)
    #   results = resp.json()["results"]
"""

import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import argparse

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, ModelRegistry
from vllm.model_executor.models.registry import _MULTIMODAL_MODELS
from vllm.sampling_params import SamplingParams

from molmoact import MolmoActForActionReasoning, MolmoActParser
from robot_utils import get_image_resize_size, set_seed_everywhere
from run_libero_eval_vllm import get_libero_image, get_libero_wrist_image
# Register the model with vLLM
ModelRegistry.register_model("MolmoActForActionReasoning", MolmoActForActionReasoning)
_MULTIMODAL_MODELS["MolmoActForActionReasoning"] = ("molmoact", "MolmoActForActionReasoning")


def crop_and_resize_pil(img: Image.Image, crop_scale: float) -> Image.Image:
    """
    Center‐crop a PIL image to crop_scale of its area,
    then resize back to the ORIGINAL image size.
    """
    w, h = img.size
    # sqrt(crop_scale) to get relative side length
    rel = math.sqrt(crop_scale)
    cw, ch = int(w * rel), int(h * rel)
    left = (w - cw) // 2
    top = (h - ch) // 2
    cropped = img.crop((left, top, left + cw, top + ch))
    # resize back to the original dimensions (w, h)
    return cropped.resize((w, h), Image.BILINEAR)


def center_crop_image(img: Image.Image) -> Image.Image:
    # fixed 0.9 area scale
    return crop_and_resize_pil(img, 0.9)


def normalize_gripper_action(action, binarize=True):
    """
    Changes gripper action (last dimension of action vector) from [0,1] to [-1,+1].
    """
    # Convert to numpy array if it's a list
    if isinstance(action, list):
        action = np.array(action)
    
    # Just normalize the last action to [-1,+1].
    orig_low, orig_high = 0.0, 1.0
    action[..., -1] = 2 * (action[..., -1] - orig_low) / (orig_high - orig_low) - 1

    if binarize:
        # Binarize to -1 or +1.
        action[..., -1] = np.sign(action[..., -1])

    return action


def invert_gripper_action(action):
    """
    Flips the sign of the gripper action (last dimension of action vector).
    """
    # Convert to numpy array if it's a list
    if isinstance(action, list):
        action = np.array(action)
    
    action[..., -1] = action[..., -1] * -1.0
    return action


@dataclass
class MolmoActServerConfig:
    """Configuration for the MolmoAct server."""

    checkpoint: str
    task_suite_name: str = "libero_spatial"
    seed: int = 7
    
    # Server configuration
    host: str = "0.0.0.0"
    port: int = 8000
    
    # vLLM configuration
    tensor_parallel_size: Optional[int] = None
    gpu_memory_utilization: float = 0.95
    dtype: str = "bfloat16"
    
    # Generation parameters
    max_tokens: int = 512
    temperature: float = 0.0


class MolmoActPolicyServer:
    """
    Thin wrapper around the LIBERO/MolmoAct policy used in `run_libero_eval_vllm.py`.

    The server holds:
        - cfg: MolmoActServerConfig
        - model: vLLM LLM instance
        - processor: HF processor
        - parser: MolmoActParser
        - sampling_params: SamplingParams
    """

    def __init__(self, cfg: MolmoActServerConfig):
        self.cfg = cfg

        # Seed for reproducibility
        set_seed_everywhere(cfg.seed)

        # Get expected image dimensions
        self.resize_size = get_image_resize_size()

        # Determine unnorm_key based on task suite
        self.unnorm_key = self._get_unnorm_key(cfg.task_suite_name)

        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            cfg.checkpoint,
            use_fast=True,
            trust_remote_code=True,
            torch_dtype="bfloat16",
            device_map="auto",
            padding_side="left",
        )

        # Load vLLM model
        tensor_parallel_size = cfg.tensor_parallel_size
        if tensor_parallel_size is None:
            tensor_parallel_size = torch.cuda.device_count()

        self.model = LLM(
            model=cfg.checkpoint,
            trust_remote_code=True,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            dtype=cfg.dtype,
        )

        # Setup sampling parameters
        self.sampling_params = SamplingParams(
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
        )

        # Load parser
        self.parser = MolmoActParser.from_pretrained(cfg.checkpoint)

    @staticmethod
    def _get_unnorm_key(task_suite_name: str) -> str:
        """Map task suite name to unnorm_key."""
        mapping = {
            "libero_spatial": "libero_spatial_no_noops_modified",
            "libero_object": "libero_object_no_noops_modified",
            "libero_goal": "libero_goal_no_noops_modified",
            "libero_10": "libero_10_no_noops_modified",
            "libero_90": "libero_90_no_noops_modified",
        }
        return mapping.get(task_suite_name, "libero_spatial_no_noops_modified")

    def _preprocess_images(self, obs_in) -> list[Image.Image]:
        """
        Preprocess images: convert to PIL, center crop, and return as list.
        
        Args:
            obs_in: Observation dict with either:
                - 'agentview_image' and 'robot0_eye_in_hand_image' (LIBERO format), or
                - 'full_image' and 'wrist_image' (API format)
        
        Returns:
            List of PIL Images [agentview, wrist]
        """
        # Handle both field name formats (API format vs LIBERO format)
        if 'full_image' in obs_in or 'wrist_image' in obs_in:
            # Convert from API format to LIBERO format
            if 'full_image' in obs_in:
                obs_in['agentview_image'] = np.asarray(obs_in['full_image'], dtype=np.uint8)
            if 'wrist_image' in obs_in:
                obs_in['robot0_eye_in_hand_image'] = np.asarray(obs_in['wrist_image'], dtype=np.uint8)
        
        # Ensure fields exist and are numpy arrays
        if 'agentview_image' not in obs_in:
            raise ValueError("Observation must contain either 'agentview_image' or 'full_image'")
        if 'robot0_eye_in_hand_image' not in obs_in:
            raise ValueError("Observation must contain either 'robot0_eye_in_hand_image' or 'wrist_image'")
        
        # Convert to numpy arrays if not already
        obs_in['agentview_image'] = np.asarray(obs_in['agentview_image'], dtype=np.uint8)
        obs_in['robot0_eye_in_hand_image'] = np.asarray(obs_in['robot0_eye_in_hand_image'], dtype=np.uint8)
        
        full_image = get_libero_image(obs_in, self.resize_size)
        wrist_image = get_libero_wrist_image(obs_in, self.resize_size)
        # Convert to PIL Images
        agentview_pil = Image.fromarray(full_image)
        wrist_pil = Image.fromarray(wrist_image)
        
        # Apply center crop
        agentview_pil = center_crop_image(agentview_pil)
        wrist_pil = center_crop_image(wrist_pil)
        
        return [agentview_pil, wrist_pil]

    def act(self, payload: Dict[str, Any]) -> JSONResponse:
        """
        FastAPI-compatible handler.

        Expected payload:
            {
                "observation": {
                    "full_image": <H x W x 3 uint8 image as nested lists>,
                    "wrist_image": <H x W x 3 uint8 image as nested lists>,
                    "state": <1D list of floats>
                },
                "task_description": "<str>"
            }
        """
        # Parse observation and task description
        assert "observation" in payload, "Missing 'observation' field in request payload."
        assert "task_description" in payload, "Missing 'task_description' field in request payload."

        obs_in = payload["observation"]
        task_description = payload["task_description"]

        
        # Preprocess images
        imgs = self._preprocess_images(obs_in)

        # Build prompt (matching run_libero_eval_vllm.py)
        prompt = (
            f"The task is {task_description}. "
            "What is the action that the robot should take. "
            f"To figure out the action that the robot should take to {task_description}, "
            "let's think through it step by step. "
            "First, what is the depth map for the first image? "
            "Second, what is the trajectory of the end effector in the first image? "
            "Based on the depth map of the first image and the trajectory of the end effector in the first image, "
            "along with other images from different camera views as additional information, "
            "what is the action that the robot should take?"
        )

        # Apply chat template
        text = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [dict(type="text", text=prompt)]
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

        # Build inputs for vLLM
        inputs = [
            {
                "prompt": text,
                "multi_modal_data": {
                    "image": [imgs]
                },
            },
        ]

        # Generate action
        try:
            outputs = self.model.generate(inputs, sampling_params=self.sampling_params)
            generated_text = outputs[0].outputs[0].text

            # Parse action from generated text
            action_matrix = self.parser.parse_action(generated_text, unnorm_key=self.unnorm_key)

            if (
                action_matrix is None
                or (isinstance(action_matrix, (list, tuple)) and len(action_matrix) == 0)
                or (isinstance(action_matrix, np.ndarray) and action_matrix.size == 0)
            ):
                raise ValueError("parse_action produced no action (None/empty).")

            # Process all actions in the chunk (matching run_libero_eval_vllm.py behavior)
            processed_actions = []
            if isinstance(action_matrix, list):
                # Handle list of action vectors
                for single_action in action_matrix:
                    action = np.array(single_action)

                    if len(action) != 7:
                        raise ValueError(f"Expected action of length 7, got {len(action)}")
                    
                    # Post-process gripper as in `run_libero_eval_vllm.py`
                    action = normalize_gripper_action(action, binarize=True)
                    action = invert_gripper_action(action)
                    
                    processed_actions.append(action.tolist())
            else:
                # Single action (convert to list format)
                return JSONResponse({"error": "Expected action matrix, got single action"}, status_code=500)

            # Return all actions in the chunk
            return JSONResponse({"actions": processed_actions, 'agentview': np.array(imgs[0]).tolist()})

        except Exception as e:
            # Return zero action on error (matching error handling in run_libero_eval_vllm.py)
            print(f"Error in act(): {e}")
            error_action = np.zeros(7)
            # return error status code
            return JSONResponse({"error": str(e)}, status_code=500)

    def act_batch(self, payload: Dict[str, Any]) -> JSONResponse:
        """
        FastAPI-compatible batch handler.

        Expected payload:
            {
                "observations": [
                    {
                        "full_image": <H x W x 3 uint8 image as nested lists>,
                        "wrist_image": <H x W x 3 uint8 image as nested lists>,
                        "state": <1D list of floats>
                    },
                    ...
                ],
                "task_descriptions": [
                    "<string natural-language instruction>",
                    ...
                ]
            }
        
        Returns:
            {
                "results": [
                    {
                        "actions": <list of 1D lists, each length == 7>,
                        "agentview": <H x W x 3 uint8 image as nested lists>
                    },
                    ...
                ],
                "errors": [<error messages for failed items, if any>]
            }
        """
        # Parse batch payload
        assert "observations" in payload, "Missing 'observations' field in request payload."
        assert "task_descriptions" in payload, "Missing 'task_descriptions' field in request payload."
        
        observations = payload["observations"]
        task_descriptions = payload["task_descriptions"]
        
        if not isinstance(observations, list) or len(observations) == 0:
            return JSONResponse({"error": "Expected non-empty list in 'observations' field"}, status_code=400)
        
        if not isinstance(task_descriptions, list) or len(task_descriptions) == 0:
            return JSONResponse({"error": "Expected non-empty list in 'task_descriptions' field"}, status_code=400)
        
        if len(observations) != len(task_descriptions):
            return JSONResponse(
                {"error": f"Mismatch: got {len(observations)} observations but {len(task_descriptions)} task_descriptions"},
                status_code=400
            )

        # Preprocess all images and build prompts
        batch_inputs = []
        batch_imgs = []
        
        for obs_in, task_description in zip(observations, task_descriptions):
            
            # Preprocess images
            imgs = self._preprocess_images(obs_in)
            batch_imgs.append(imgs)
            
            # Build prompt (matching run_libero_eval_vllm.py)
            prompt = (
                f"The task is {task_description}. "
                "What is the action that the robot should take. "
                f"To figure out the action that the robot should take to {task_description}, "
                "let's think through it step by step. "
                "First, what is the depth map for the first image? "
                "Second, what is the trajectory of the end effector in the first image? "
                "Based on the depth map of the first image and the trajectory of the end effector in the first image, "
                "along with other images from different camera views as additional information, "
                "what is the action that the robot should take?"
            )
            
            # Apply chat template
            text = self.processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [dict(type="text", text=prompt)]
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            
            # Build input for vLLM
            batch_inputs.append({
                "prompt": text,
                "multi_modal_data": {
                    "image": [imgs]
                },
            })

        # Generate actions for all items in batch
        try:
            outputs = self.model.generate(batch_inputs, sampling_params=self.sampling_params)
            
            # Process results for each item
            results = []
            errors = []
            
            for i, output in enumerate(outputs):
                try:
                    generated_text = output.outputs[0].text
                    
                    # Parse action from generated text
                    action_matrix = self.parser.parse_action(generated_text, unnorm_key=self.unnorm_key)
                    
                    if (
                        action_matrix is None
                        or (isinstance(action_matrix, (list, tuple)) and len(action_matrix) == 0)
                        or (isinstance(action_matrix, np.ndarray) and action_matrix.size == 0)
                    ):
                        raise ValueError("parse_action produced no action (None/empty).")
                    
                    # Process all actions in the chunk (matching run_libero_eval_vllm.py behavior)
                    processed_actions = []
                    if isinstance(action_matrix, list):
                        # Handle list of action vectors
                        for single_action in action_matrix:
                            action = np.array(single_action)
                            
                            if len(action) != 7:
                                raise ValueError(f"Expected action of length 7, got {len(action)}")
                            
                            # Post-process gripper as in `run_libero_eval_vllm.py`
                            action = normalize_gripper_action(action, binarize=True)
                            action = invert_gripper_action(action)
                            
                            processed_actions.append(action.tolist())
                    else:
                        raise ValueError("Expected action matrix, got single action")
                    
                    # Store result for this item
                    results.append({
                        "actions": processed_actions,
                        "agentview": np.array(batch_imgs[i][0]).tolist()
                    })
                    
                except Exception as e:
                    # Record error for this item but continue processing others
                    error_msg = f"Error processing batch item {i}: {str(e)}"
                    print(error_msg)
                    errors.append(error_msg)
                    results.append(None)  # Placeholder for failed item
            
            # Return results
            response_data = {"results": results}
            if errors:
                response_data["errors"] = errors
            
            return JSONResponse(response_data)
            
        except Exception as e:
            # Return error if batch generation fails entirely
            error_msg = f"Error in act_batch(): {e}"
            print(error_msg)
            return JSONResponse({"error": error_msg}, status_code=500)


# Mapping from task suite name to checkpoint
TASK_SUITE_TO_CHECKPOINT = {
    "libero_spatial": "allenai/MolmoAct-7B-D-LIBERO-Spatial-0812",
    "libero_object": "allenai/MolmoAct-7B-D-LIBERO-Object-0812",
    "libero_goal": "allenai/MolmoAct-7B-D-LIBERO-Goal-0812",
    "libero_10": "allenai/MolmoAct-7B-D-LIBERO-10-0812",  # if available
    "libero_90": "allenai/MolmoAct-7B-D-LIBERO-90-0812",  # if available
}

def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description="MolmoAct LIBERO Policy Server")
    p.add_argument("--checkpoint", type=str, required=False, default=None,
                   help="Path to model checkpoint. If not provided, will use default checkpoint for the specified task suite.")
    p.add_argument("--task_suite_name", type=str, default="libero_spatial",
                   choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
                   help="LIBERO task suite name")
    p.add_argument("--seed", type=int, default=7, help="Random seed")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    p.add_argument("--port", type=int, default=8000, help="Server port")
    p.add_argument("--tensor_parallel_size", type=int, default=None,
                   help="Tensor parallel size (default: number of GPUs)")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.95,
                   help="GPU memory utilization for vLLM")
    p.add_argument("--dtype", type=str, default="bfloat16", help="Model dtype")
    p.add_argument("--max_tokens", type=int, default=512, help="Max generation tokens")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    return p.parse_args()


def main():
    """Entry point for the MolmoAct LIBERO policy server."""
    args = parse_args()

    # Auto-select checkpoint if not provided
    checkpoint = args.checkpoint
    if checkpoint is None:
        if args.task_suite_name not in TASK_SUITE_TO_CHECKPOINT:
            raise ValueError(f"No default checkpoint for task suite '{args.task_suite_name}'. Available task suites: {list(TASK_SUITE_TO_CHECKPOINT.keys())}")
        checkpoint = TASK_SUITE_TO_CHECKPOINT[args.task_suite_name]
        print(f"Using default checkpoint for task suite '{args.task_suite_name}': {checkpoint}")

    # Create config from args
    cfg = MolmoActServerConfig(
        checkpoint=checkpoint,
        task_suite_name=args.task_suite_name,
        seed=args.seed,
        host=args.host,
        port=args.port,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    # Create policy server (loads model + processor + parser once on startup)
    server = MolmoActPolicyServer(cfg)

    # Wire up FastAPI
    app = FastAPI()
    app.post("/act")(server.act)
    app.post("/act_batch")(server.act_batch)
    
    @app.get("/health")
    def health_check():
        """Health check endpoint to verify server is online."""
        return {"status": "online", "service": "molmoact_policy_server"}
    

    # Run Uvicorn
    print(f"Starting MolmoAct server on {cfg.host}:{cfg.port}")
    print(f"Checkpoint: {cfg.checkpoint}")
    print(f"Task suite: {cfg.task_suite_name}")
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()

