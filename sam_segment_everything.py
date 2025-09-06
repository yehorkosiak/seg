#!/usr/bin/env python3
"""
SAM (Segment Anything Model) Based Object Segmentation
Uses SAM AutomaticMaskGenerator to segment everything in an image,
producing discrete object crops similar to useclaimready.ai samples.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import urllib.request
from tqdm import tqdm
import sys

try:
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("SAM not available. Install with: pip install git+https://github.com/facebookresearch/segment-anything.git")


class SAMSegmentEverything:
    def __init__(self, model_type: str = "vit_h", device: str = "auto"):
        """
        Initialize SAM segmentation system
        
        Args:
            model_type: SAM model type ('vit_h', 'vit_l', 'vit_b')
            device: Device to use ('cuda', 'cpu', 'auto')
        """
        if not SAM_AVAILABLE:
            raise ImportError("SAM not available. Install with: pip install git+https://github.com/facebookresearch/segment-anything.git")
            
        self.model_type = model_type
        self.device = self._setup_device(device)
        self.model_path = self._get_model_path()
        self.sam = None
        self.mask_generator = None
        
        # SAM model URLs
        self.model_urls = {
            "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
            "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth", 
            "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        }
        
    def _setup_device(self, device: str) -> str:
        """Setup computing device"""
        if device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def _get_model_path(self) -> Path:
        """Get path for model checkpoint"""
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        return model_dir / f"sam_{self.model_type}.pth"
    
    def download_model(self) -> bool:
        """Download SAM model checkpoint if not exists"""
        if self.model_path.exists():
            print(f"Model {self.model_type} already exists at {self.model_path}")
            return True
            
        print(f"Downloading SAM {self.model_type} model...")
        url = self.model_urls[self.model_type]
        
        try:
            # Create models directory
            self.model_path.parent.mkdir(exist_ok=True)
            
            # Download with progress bar
            def show_progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                if total_size > 0:
                    percent = min(100, downloaded * 100 / total_size)
                    sys.stdout.write(f"\rDownloading: {percent:.1f}%")
                    sys.stdout.flush()
            
            urllib.request.urlretrieve(url, self.model_path, show_progress)
            print(f"\nModel downloaded successfully to {self.model_path}")
            return True
            
        except Exception as e:
            print(f"Error downloading model: {e}")
            return False
    
    def load_model(self) -> bool:
        """Load SAM model and initialize mask generator"""
        if not self.model_path.exists():
            print("Model not found. Downloading...")
            if not self.download_model():
                return False
        
        try:
            print(f"Loading SAM {self.model_type} model...")
            self.sam = sam_model_registry[self.model_type](checkpoint=str(self.model_path))
            self.sam.to(device=self.device)
            
            # Initialize mask generator with memory-optimized parameters
            self.mask_generator = SamAutomaticMaskGenerator(
                model=self.sam,
                points_per_side=16,           # Reduced grid density to save memory
                pred_iou_thresh=0.80,         # Slightly lower quality threshold
                stability_score_thresh=0.85,  # Reduced stability requirement
                crop_n_layers=0,              # No multi-scale cropping to save memory
                crop_n_points_downscale_factor=1,
                min_mask_region_area=2000,    # Filter more small regions
                box_nms_thresh=0.7,           # Non-max suppression for boxes
            )
            
            print(f"SAM model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def generate_masks(self, image: np.ndarray) -> List[Dict]:
        """Generate all object masks in image"""
        if self.mask_generator is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        print("Generating masks with SAM...")
        masks = self.mask_generator.generate(image)
        print(f"Generated {len(masks)} initial masks")
        return masks
    
    def filter_masks(self, masks: List[Dict], image_shape: Tuple[int, int]) -> List[Dict]:
        """Filter masks to get quality objects similar to useclaimready.ai samples"""
        if not masks:
            return []
        
        print("Filtering masks for quality objects...")
        
        filtered = []
        image_area = image_shape[0] * image_shape[1]
        
        for mask_data in masks:
            mask = mask_data['segmentation']
            bbox = mask_data['bbox']  # [x, y, width, height]
            area = mask_data['area']
            stability_score = mask_data['stability_score']
            predicted_iou = mask_data['predicted_iou']
            
            # Calculate additional metrics
            x, y, w, h = bbox
            aspect_ratio = w / h if h > 0 else float('inf')
            
            # Size filtering - avoid too small or too large objects
            min_area = 500        # Minimum meaningful object size
            max_area = image_area * 0.25  # Max 25% of image
            
            if area < min_area or area > max_area:
                continue
            
            # Aspect ratio filtering - avoid very thin slices
            if aspect_ratio > 10 or aspect_ratio < 0.1:
                continue
                
            # Dimension filtering - minimum width and height
            if w < 30 or h < 30:
                continue
                
            # Quality filtering - high standards like useclaimready.ai
            if stability_score < 0.90 or predicted_iou < 0.85:
                continue
            
            # Compactness check - prefer compact objects over sprawling regions
            mask_area = np.sum(mask)
            bbox_area = w * h
            compactness = mask_area / bbox_area if bbox_area > 0 else 0
            
            if compactness < 0.4:  # Object should fill reasonable portion of bounding box
                continue
            
            filtered.append({
                'mask': mask,
                'bbox': bbox,
                'area': area,
                'stability_score': stability_score,
                'predicted_iou': predicted_iou,
                'aspect_ratio': aspect_ratio,
                'compactness': compactness
            })
        
        # Sort by quality (combination of stability and IoU)
        filtered.sort(key=lambda x: x['stability_score'] * x['predicted_iou'], reverse=True)
        
        # Limit to reasonable number of objects
        max_objects = 100
        filtered = filtered[:max_objects]
        
        print(f"Filtered to {len(filtered)} quality objects")
        return filtered
    
    def extract_objects(self, image: np.ndarray, masks: List[Dict], 
                       output_dir: str = "output/extracted_objects") -> List[str]:
        """Extract individual objects as clean crops"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Clear previous extractions
        for file in Path(output_dir).glob("*.jpg"):
            file.unlink()
        
        extracted_files = []
        base_name = Path("SAM_objects")
        
        print(f"Extracting {len(masks)} objects...")
        
        for i, mask_data in enumerate(tqdm(masks, desc="Extracting objects")):
            try:
                bbox = mask_data['bbox']
                x, y, w, h = [int(coord) for coord in bbox]
                
                # Calculate adaptive padding based on object size (useclaimready.ai style)
                object_size = min(w, h)
                if object_size < 50:  # Small objects (knobs, handles, small tools)
                    padding_percent = 0.60  # 60% padding for identification context
                elif object_size < 100:  # Medium-small objects (dispensers, bottles)
                    padding_percent = 0.45  # 45% padding for good context
                elif object_size < 200:  # Medium objects (small appliances, bowls)
                    padding_percent = 0.30  # 30% padding for moderate context
                elif object_size < 350:  # Large objects (appliances, large items)
                    padding_percent = 0.20  # 20% padding for minimal context
                else:  # Very large objects (cabinets, counters, large appliances)
                    padding_percent = 0.12  # 12% minimal padding
                
                pad_x = int(w * padding_percent)
                pad_y = int(h * padding_percent)
                
                # Apply padding
                x_padded = x - pad_x
                y_padded = y - pad_y
                w_padded = w + (2 * pad_x)
                h_padded = h + (2 * pad_y)
                
                # Ensure minimum crop size for very small objects
                min_crop_size = 80  # Minimum viable crop size for labeling
                if w_padded < min_crop_size:
                    extra_w = (min_crop_size - w_padded) // 2
                    x_padded -= extra_w
                    w_padded = min_crop_size
                if h_padded < min_crop_size:
                    extra_h = (min_crop_size - h_padded) // 2
                    y_padded -= extra_h
                    h_padded = min_crop_size
                
                # Ensure coordinates are within image bounds
                x_padded = max(0, x_padded)
                y_padded = max(0, y_padded)
                w_padded = min(w_padded, image.shape[1] - x_padded)
                h_padded = min(h_padded, image.shape[0] - y_padded)
                
                if w_padded <= 0 or h_padded <= 0:
                    continue
                
                # Extract clean rectangular crop with padding
                object_crop = image[y_padded:y_padded+h_padded, x_padded:x_padded+w_padded].copy()
                
                # Skip if crop is too small
                if object_crop.shape[0] < 10 or object_crop.shape[1] < 10:
                    continue
                
                # Save object
                filename = f"{base_name}_{i+1:04d}.jpg"
                filepath = Path(output_dir) / filename
                
                # Convert RGB to BGR for OpenCV
                object_bgr = cv2.cvtColor(object_crop, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(filepath), object_bgr)
                
                extracted_files.append(str(filepath))
                
            except Exception as e:
                print(f"Error extracting object {i+1}: {e}")
                continue
        
        print(f"Successfully extracted {len(extracted_files)} objects")
        return extracted_files
    
    def create_visualization(self, image: np.ndarray, masks: List[Dict],
                           output_path: str = "output/visualizations/sam_results.jpg"):
        """Create visualization showing detected objects"""
        os.makedirs(Path(output_path).parent, exist_ok=True)
        
        fig, ax = plt.subplots(1, 1, figsize=(15, 10))
        ax.imshow(image)
        
        # Overlay masks and bounding boxes
        for i, mask_data in enumerate(masks):
            mask = mask_data['mask']
            bbox = mask_data['bbox']
            
            # Show mask with transparency
            color = np.random.rand(3)
            colored_mask = np.zeros_like(image, dtype=np.float32)
            colored_mask[:, :, 0] = color[0]
            colored_mask[:, :, 1] = color[1] 
            colored_mask[:, :, 2] = color[2]
            
            # Apply mask
            mask_3d = np.stack([mask, mask, mask], axis=2)
            colored_mask = colored_mask * mask_3d
            
            ax.imshow(colored_mask, alpha=0.3)
            
            # Draw bounding box
            x, y, w, h = bbox
            rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=2)
            ax.add_patch(rect)
            
            # Add object number
            ax.text(x, y-5, str(i+1), color='white', fontsize=8, 
                   bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.7))
        
        ax.set_title(f"SAM Segmentation Results - {len(masks)} Objects Detected", fontsize=14)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualization saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="SAM-based object segmentation")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default="vit_h", choices=["vit_h", "vit_l", "vit_b"],
                      help="SAM model type")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                      help="Device to use")
    parser.add_argument("--output-dir", default="output/extracted_objects",
                      help="Output directory for extracted objects")
    
    args = parser.parse_args()
    
    # Load and preprocess image
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found at {image_path}")
        return
    
    print(f"Loading image: {image_path}")
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize image if too large to reduce memory usage
    max_size = 1024
    h, w = image.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(f"Resized image from {w}x{h} to {new_w}x{new_h} to reduce memory usage")
    
    # Initialize SAM segmenter
    segmenter = SAMSegmentEverything(model_type=args.model, device=args.device)
    
    # Load model
    if not segmenter.load_model():
        print("Failed to load SAM model")
        return
    
    # Generate masks
    masks = segmenter.generate_masks(image)
    
    # Filter for quality objects
    filtered_masks = segmenter.filter_masks(masks, image.shape[:2])
    
    if not filtered_masks:
        print("No quality objects found")
        return
    
    # Extract objects
    extracted_files = segmenter.extract_objects(image, filtered_masks, args.output_dir)
    
    # Create visualization
    segmenter.create_visualization(image, filtered_masks)
    
    print(f"\nSAM Segmentation Complete!")
    print(f"Extracted {len(extracted_files)} objects")
    print(f"Objects saved to: {args.output_dir}")
    print("\nThis approach uses SAM (Segment Anything) to find complete objects")
    print("similar to useclaimready.ai samples, avoiding fragmentation issues.")


if __name__ == "__main__":
    main()