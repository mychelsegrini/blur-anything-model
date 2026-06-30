"""
Blurs anything from a list of targets.
"""

import os
import glob
from typing import Optional, List, Any
from dotenv import load_dotenv

import torch
import cv2
import numpy as np
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable: Any, **_kwargs: Any) -> Any:
        return iterable

def process_and_blur_images(
    sam3_path: str,
    input_dir: str,
    output_dir: str,
    device: torch.device,
    target_objects: List[str] = ["person", "license plate", "human", "car tag", "vehicle registration plate"]
) -> None:
    """
    Loads the SAM 3 model, processes a folder of images to detect multiple target objects,
    and applies a Gaussian blur to their combined silhouettes using OpenCV.

    Args:
        sam3_path (str): The absolute path to the SAM 3 model checkpoint.
        input_dir (str): The directory containing the original raw images.
        output_dir (str): The directory where the blurred images will be saved.
        device (torch.device): The hardware device (CPU or CUDA) to run inference on.
        target_objects (List[str]): A list of text prompts to search for in each image.
    """
    # Load the model
    print("Loading SAM 3 backbone and processor...")
    model = build_sam3_image_model(checkpoint_path=sam3_path)
    processor = Sam3Processor(model)

    os.makedirs(output_dir, exist_ok=True)

    # Gather all valid images in the target directory
    image_paths: List[str] = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))

    if not image_paths:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_paths)} images. Starting batch processing...")

    for img_path in tqdm(image_paths, desc="Blurring Targets"):
        # Load an image
        image: Image.Image = Image.open(img_path).convert("RGB")
        filename: str = os.path.basename(img_path)
        
        # Convert original PIL image to OpenCV format (RGB -> BGR)
        original_bgr: np.ndarray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        output_filepath: str = os.path.join(output_dir, filename)

        # 1. Initialize an empty master mask (all zeros) for the image
        master_mask: np.ndarray = np.zeros(original_bgr.shape[:2], dtype=np.uint8)
        found_any_target: bool = False

        # Explicitly requesting bfloat16 to prevent dtype mismatch crashes with SAM 3
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            inference_state = processor.set_image(image)
            
            # 2. Loop through every object we want to blur
            for prompt in target_objects:
                output = processor.set_text_prompt(state=inference_state, prompt=prompt)
                masks: Optional[torch.Tensor] = output.get("masks")

                # If the model found this specific object, add it to the master mask
                if masks is not None and len(masks) > 0:
                    found_any_target = True
                    masks_np: np.ndarray = masks.cpu().numpy()
                    
                    H: int = masks_np.shape[-2]
                    W: int = masks_np.shape[-1]
                    masks_np = masks_np.reshape(-1, H, W)
                    
                    # Flatten all instances of this prompt into a single 2D mask
                    prompt_mask: np.ndarray = np.any(masks_np > 0, axis=0).astype(np.uint8)
                    
                    # Combine it with masks from previous prompts using logical OR
                    master_mask = np.logical_or(master_mask, prompt_mask).astype(np.uint8)

        # ==============================================================================
        # OPENCV GAUSSIAN BLURRING LOGIC
        # ==============================================================================
        if found_any_target:
            # 3. Create a heavily blurred version of the entire original image
            blurred_bgr: np.ndarray = cv2.GaussianBlur(original_bgr, (99, 99), 0)

            # 4. Blend the images using the combined master mask
            mask_3d: np.ndarray = master_mask[:, :, np.newaxis]
            final_image: np.ndarray = np.where(mask_3d == 1, blurred_bgr, original_bgr)

            # 5. Save the final output
            cv2.imwrite(output_filepath, final_image)
        else:
            # If nothing was detected, save the original image
            cv2.imwrite(output_filepath, original_bgr)

    print(f"Saved {len(image_paths)} images to {output_dir}.")


def main() -> None:
    """Main execution block to set up paths and trigger the processing pipeline."""
    # Get paths from environment variables
    load_dotenv()
    
    ROOT_PATH: Optional[str] = os.getenv("ROOT_PATH")
    if not ROOT_PATH:
        raise ValueError("ROOT_PATH environment variable is not set. Please check your .env file.")
        
    SAM3_RELATIVE_PATH: Optional[str] = os.getenv("SAM3_RELATIVE_PATH")
    BLUR_RELATIVE_PATH: Optional[str] = os.getenv("BLUR_RELATIVE_PATH")
    
    if not SAM3_RELATIVE_PATH or not BLUR_RELATIVE_PATH:
        raise ValueError("SAM3_RELATIVE_PATH or BLUR_RELATIVE_PATH environment variables are not set.")

    SAM3_PATH: str = os.path.join(ROOT_PATH, SAM3_RELATIVE_PATH)
    BLUR_PATH: str = os.path.join(ROOT_PATH, BLUR_RELATIVE_PATH)
    
    # Input/Output paths defined relative to the BLUR_RELATIVE_PATH
    INPUT_DIR: str = os.path.join(BLUR_PATH, "input")
    OUTPUT_DIR: str = os.path.join(BLUR_PATH, "output")

    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # You can easily expand this list to include synonyms for better accuracy
    targets_to_blur: List[str] = ["person", "license plate", "car tag"]

    # Kick off the batch processing
    process_and_blur_images(
        sam3_path=SAM3_PATH,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        device=device,
        target_objects=targets_to_blur
    )

if __name__ == "__main__":
    main()