"""
YOLOE Detector Wrapper

A comprehensive wrapper for the YOLOE model providing easy-to-use detection
with text prompts, visual prompts, and prompt-free inference.
"""

import os
import torch
from typing import Dict, List, Optional, Union, Tuple
from pathlib import Path
import logging
from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLOEDetector:
    """
    YOLOE model wrapper for object detection and segmentation.
    
    Supports three modes:
    - Text prompts: Natural language descriptions
    - Visual prompts: Visual examples for detection  
    - Prompt-free: Built-in vocabulary detection
    """
    
    AVAILABLE_MODELS = {
        # Text/Visual prompt models
        'yoloe-v8-s': 'yoloe-v8s-seg.pt',
        'yoloe-v8-m': 'yoloe-v8m-seg.pt', 
        'yoloe-v8-l': 'yoloe-v8l-seg.pt',
        'yoloe-11-s': 'yoloe-11s-seg.pt',
        'yoloe-11-m': 'yoloe-11m-seg.pt',
        'yoloe-11-l': 'yoloe-11l-seg.pt',
        # Prompt-free models
        'yoloe-v8-s-pf': 'yoloe-v8s-seg-pf.pt',
        'yoloe-v8-m-pf': 'yoloe-v8m-seg-pf.pt', 
        'yoloe-v8-l-pf': 'yoloe-v8l-seg-pf.pt',
        'yoloe-11-s-pf': 'yoloe-11s-seg-pf.pt',
        'yoloe-11-m-pf': 'yoloe-11m-seg-pf.pt',
        'yoloe-11-l-pf': 'yoloe-11l-seg-pf.pt',
        # COCO transfer models
        'yoloe-v8-s-coco': 'yoloe-v8s-seg-coco.pt',
        'yoloe-v8-m-coco': 'yoloe-v8m-seg-coco.pt', 
        'yoloe-v8-l-coco': 'yoloe-v8l-seg-coco.pt',
        'yoloe-11-s-coco': 'yoloe-11s-seg-coco.pt',
        'yoloe-11-m-coco': 'yoloe-11m-seg-coco.pt',
        'yoloe-11-l-coco': 'yoloe-11l-seg-coco.pt'
    }
    
    def __init__(
        self, 
        model_size: str = 's',
        model_version: str = 'v8',
        device: Optional[str] = None,
        confidence_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        enable_relationships: bool = False,
        relationship_config: Optional[Union[str, Dict]] = None
    ):
        """
        Initialize YOLOE detector.
        
        Args:
            model_size: Model size ('s', 'm', 'l')
            model_version: Model version ('v8', '11')
            device: Device to run inference on ('cpu', 'cuda', 'mps')
            confidence_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            enable_relationships: Enable parent-child relationship detection
            relationship_config: Path to config file or config dictionary
        """
        self.model_size = model_size.lower()
        self.model_version = model_version
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.enable_relationships = enable_relationships
        
        # Auto-detect device if not specified
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        
        self.device = torch.device(device)
        logger.info(f"Using device: {self.device}")
        
        # Relationship analysis setup
        self.relationship_analyzer = None
        if self.enable_relationships:
            self._init_relationship_analyzer(relationship_config)
        
        # Model setup
        self.model = None
        self.model_path = None
        self._load_model()
        
    def _get_model_key(self, prompt_type: str = 'text') -> str:
        """Get the appropriate model key based on prompt type."""
        base_key = f'yoloe-{self.model_version}-{self.model_size}'
        
        if prompt_type == 'free':
            model_key = f'{base_key}-pf'
        elif prompt_type == 'coco':
            model_key = f'{base_key}-coco'
        else:  # text or visual
            model_key = base_key
            
        return model_key
    
    def _load_model(self, prompt_type: str = 'text'):
        """Load the YOLOE model from Hugging Face."""
        model_key = self._get_model_key(prompt_type)
        
        if model_key not in self.AVAILABLE_MODELS:
            available = ', '.join(self.AVAILABLE_MODELS.keys())
            raise ValueError(f"Model {model_key} not available. Choose from: {available}")
        
        model_filename = self.AVAILABLE_MODELS[model_key]
        
        # Create models directory
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        model_path = models_dir / model_filename
        
        # Download model if not exists
        if not model_path.exists():
            logger.info(f"Downloading {model_filename}...")
            try:
                downloaded_path = hf_hub_download(
                    repo_id="jameslahm/yoloe",
                    filename=model_filename,
                    local_dir=models_dir,
                    local_dir_use_symlinks=False
                )
                self.model_path = Path(downloaded_path)
            except Exception as e:
                logger.error(f"Failed to download model: {e}")
                raise
        else:
            self.model_path = model_path
            
        logger.info(f"Model loaded from: {self.model_path}")
        
        # Load model with ultralytics
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.model_path))
            self.model.to(self.device)
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _init_relationship_analyzer(self, config: Optional[Union[str, Dict]]):
        """Initialize relationship analyzer for parent-child detection."""
        try:
            from .relationships import RelationshipAnalyzer
            self.relationship_analyzer = RelationshipAnalyzer(
                config=config if isinstance(config, dict) else None,
                config_path=config if isinstance(config, str) else None
            )
            logger.info("Relationship analyzer initialized successfully")
        except ImportError as e:
            logger.warning(f"Relationship analysis not available: {e}")
            self.enable_relationships = False
        except Exception as e:
            logger.error(f"Failed to initialize relationship analyzer: {e}")
            self.enable_relationships = False
    
    def detect_image(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        prompt: Optional[str] = None,
        prompt_type: str = 'text',
        return_masks: bool = True,
        enable_relationships: Optional[bool] = None
    ) -> Dict:
        """
        Detect objects in an image.
        
        Args:
            image: Input image (path, PIL Image, or numpy array)
            prompt: Text prompt for detection (e.g., "person, car, dog")
            prompt_type: Type of prompt ('text', 'visual', 'free')
            return_masks: Whether to return segmentation masks
            enable_relationships: Override instance setting for relationship detection
            
        Returns:
            Dictionary containing detection results with optional relationships
        """
        # Load appropriate model based on prompt type
        current_model_key = self._get_model_key(prompt_type)
        expected_filename = self.AVAILABLE_MODELS[current_model_key]
        
        # Reload model if different prompt type
        if self.model is None or not str(self.model_path).endswith(expected_filename):
            logger.info(f"Loading model for prompt type: {prompt_type}")
            self._load_model(prompt_type)
        
        # Process input image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        elif not isinstance(image, Image.Image):
            raise ValueError("Unsupported image format")
        
        # Run inference
        try:
            results = self.model(
                image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False
            )
            
            # Process results
            detections = self._process_results(results[0], return_masks)
            
            # Create basic results
            detection_results = {
                'detections': detections,
                'image_size': image.size,
                'model_info': {
                    'model': f"yoloe-{self.model_version}-{self.model_size}",
                    'confidence_threshold': self.confidence_threshold,
                    'iou_threshold': self.iou_threshold
                }
            }
            
            # Apply relationship analysis if enabled
            use_relationships = enable_relationships if enable_relationships is not None else self.enable_relationships
            if use_relationships and self.relationship_analyzer is not None and len(detections) >= 2:
                try:
                    # Convert image to numpy array for relationship analysis
                    if isinstance(image, Image.Image):
                        image_array = np.array(image)
                    else:
                        image_array = image
                    
                    # Analyze relationships
                    enhanced_results = self.relationship_analyzer.analyze(detection_results, image_array)
                    return enhanced_results
                except Exception as e:
                    logger.warning(f"Relationship analysis failed: {e}, returning basic detections")
            
            return detection_results
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            raise
    
    def _process_results(self, result, return_masks: bool = True) -> List[Dict]:
        """Process YOLO results into standardized format."""
        detections = []
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            
            # Handle class names
            if hasattr(result, 'names') and result.names:
                class_names = [result.names.get(int(cls), f"class_{int(cls)}") 
                             for cls in result.boxes.cls.cpu().numpy()]
            else:
                class_names = [f"object_{i}" for i in range(len(boxes))]
            
            # Handle masks if available and requested
            masks = None
            if return_masks and hasattr(result, 'masks') and result.masks is not None:
                masks = result.masks.data.cpu().numpy()
            
            for i, (box, conf, class_name) in enumerate(zip(boxes, confidences, class_names)):
                detection = {
                    'bbox': box.tolist(),  # [x1, y1, x2, y2]
                    'confidence': float(conf),
                    'class_name': class_name,
                    'class_id': i
                }
                
                if masks is not None and i < len(masks):
                    detection['mask'] = masks[i]
                
                detections.append(detection)
        
        return detections
    
    def detect_batch(
        self,
        images: List[Union[str, Path, Image.Image]],
        prompt: Optional[str] = None,
        prompt_type: str = 'text'
    ) -> List[Dict]:
        """
        Detect objects in multiple images.
        
        Args:
            images: List of input images
            prompt: Text prompt for detection
            prompt_type: Type of prompt
            
        Returns:
            List of detection results for each image
        """
        results = []
        for image in images:
            try:
                result = self.detect_image(image, prompt, prompt_type)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process image: {e}")
                results.append({'error': str(e), 'detections': []})
        
        return results
    
    def process_directory(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        prompt: Optional[str] = None,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    ) -> Dict:
        """
        Process all images in a directory.
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save results
            prompt: Text prompt for detection
            extensions: Valid image extensions
            
        Returns:
            Summary of processing results
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all images
        image_files = []
        for ext in extensions:
            image_files.extend(input_dir.glob(f'*{ext}'))
            image_files.extend(input_dir.glob(f'*{ext.upper()}'))
        
        logger.info(f"Found {len(image_files)} images to process")
        
        results_summary = {
            'total_images': len(image_files),
            'successful': 0,
            'failed': 0,
            'results': []
        }
        
        for image_path in image_files:
            try:
                result = self.detect_image(image_path, prompt)
                
                # Save detection results
                output_file = output_dir / f"{image_path.stem}_detections.json"
                import json
                with open(output_file, 'w') as f:
                    json.dump(result, f, indent=2, default=str)
                
                results_summary['successful'] += 1
                results_summary['results'].append({
                    'image': str(image_path),
                    'detections_count': len(result['detections']),
                    'output_file': str(output_file)
                })
                
            except Exception as e:
                logger.error(f"Failed to process {image_path}: {e}")
                results_summary['failed'] += 1
        
        logger.info(f"Processing complete: {results_summary['successful']} successful, "
                   f"{results_summary['failed']} failed")
        
        return results_summary
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        info = {
            'model_key': f"yoloe-{self.model_version}-{self.model_size}",
            'model_path': str(self.model_path) if self.model_path else None,
            'device': str(self.device),
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'enable_relationships': self.enable_relationships
        }
        
        if self.relationship_analyzer:
            info['relationship_analyzer'] = {
                'initialized': True,
                'statistics': self.relationship_analyzer.get_statistics()
            }
        
        return info