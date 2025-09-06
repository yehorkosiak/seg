# SAM Segment Everything

A comprehensive Python environment for detecting, segmenting, and extracting all objects from images using SAM (Segment Anything Model). This tool uses Meta's foundation model to segment everything in an image regardless of object class, with intelligent adaptive padding that matches professional standards.

## Features

- **SAM AutomaticMaskGenerator**: Meta's foundation model for universal object segmentation
- **Intelligent Adaptive Padding**: Small objects get more context, large objects get minimal padding
- **Quality-Based Filtering**: Uses SAM's built-in stability scores and IoU predictions
- **Clean Rectangular Crops**: Professional bounding box extraction (not irregular masks)
- **Memory Optimized**: Automatically resizes large images and uses efficient parameters
- **Ready for AI Labeling**: Produces crops suitable for downstream labeling workflows

## Key Advantages

✅ **Segments Everything**: Not limited to specific object classes like YOLO11
✅ **Professional Quality**: Matches useclaimready.ai cropping standards  
✅ **Adaptive Context**: Small objects get generous context for identification
✅ **Foundation Model**: Leverages SAM's training on massive datasets
✅ **Quality Filtering**: Built-in stability and IoU scoring ensures good objects

## Installation

```bash
# Install dependencies
pip install git+https://github.com/facebookresearch/segment-anything.git
pip install -r requirements.txt

# Models are downloaded automatically on first run
```

## Usage

```bash
# Basic usage - segments everything in an image
python sam_segment_everything.py --image "path/to/image.jpg"

# Choose model size (vit_b is fastest, vit_h is highest quality)
python sam_segment_everything.py --image "path/to/image.jpg" --model vit_h

# Specify output directory
python sam_segment_everything.py --image "path/to/image.jpg" --output-dir custom_output/

# Create visualization grid
python create_grid.py --input-dir output/extracted_objects --output grid.jpg
```

## How It Works

### 1. **SAM Detection**
- Uses SamAutomaticMaskGenerator to find all objects
- Applies quality filtering (85% stability, 80% IoU threshold)
- No class limitations - segments anything with object-like properties

### 2. **Adaptive Padding Strategy**
```python
# Intelligent padding based on object size
if object_size < 50:        # Small objects → 60% padding
elif object_size < 100:     # Medium-small → 45% padding  
elif object_size < 200:     # Medium → 30% padding
elif object_size < 350:     # Large → 20% padding
else:                       # Very large → 12% padding
```

### 3. **Quality Assurance**
- Minimum crop size constraints (80px minimum)
- Stability score filtering (≥0.85)
- IoU prediction filtering (≥0.80)
- Compactness validation (≥0.4)

## Output Structure

```
output/
├── extracted_objects/
│   ├── SAM_objects_0001.jpg  # Individual object crops
│   ├── SAM_objects_0002.jpg
│   └── ...
└── visualizations/
    ├── sam_results.jpg       # Detection visualization
    └── objects_grid.jpg      # Grid of all objects
```

## Model Files

SAM models are downloaded automatically to `models/`:
- `sam_vit_b.pth` - Base model (~375MB, fastest)
- `sam_vit_h.pth` - Huge model (~2.5GB, highest quality)

## Requirements

- Python 3.8+
- PyTorch 1.7+
- OpenCV
- SAM (Segment Anything Model)
- See `requirements.txt` for complete list

## Performance

- **Memory Optimized**: Auto-resizes images >1024px to reduce memory usage
- **Quality Focused**: Filters ~57 initial masks down to ~32 high-quality objects
- **Fast Extraction**: Processes objects at ~1500+ objects/second

## Use Cases

- **AI Training Data**: Prepare objects for machine learning labeling workflows
- **Object Cataloging**: Extract and catalog all objects from room scans
- **Inventory Management**: Automated object extraction from photos
- **Content Creation**: Extract objects for design and media projects

## Credits

Built with Meta's [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) - the foundation model for universal object segmentation.