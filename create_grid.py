#!/usr/bin/env python3
"""
Create a grid visualization of all extracted objects
"""

import cv2
import numpy as np
from pathlib import Path
import math
from rich.console import Console

console = Console()


def create_grid_visualization(objects_dir: str, output_path: str, max_objects: int = 30):
    """Create a grid showing all extracted objects"""
    objects_dir = Path(objects_dir)
    
    # Get all image files (PNG and JPG)
    image_files = sorted(list(objects_dir.glob("*.png")) + list(objects_dir.glob("*.jpg")))[:max_objects]
    
    if not image_files:
        console.print("[red]No image files found![/red]")
        return
        
    console.print(f"Creating grid with {len(image_files)} objects...")
    
    # Calculate grid size
    cols = int(math.ceil(math.sqrt(len(image_files))))
    rows = int(math.ceil(len(image_files) / cols))
    
    # Target size for each cell
    cell_size = 200
    
    # Create grid canvas
    grid_width = cols * cell_size
    grid_height = rows * cell_size
    grid = np.ones((grid_height, grid_width, 3), dtype=np.uint8) * 240  # Light gray
    
    for idx, image_file in enumerate(image_files):
        # Calculate position
        row = idx // cols
        col = idx % cols
        
        # Load image
        img = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
            
        # Handle alpha channel if present
        if img.shape[2] == 4:
            # Convert RGBA to RGB with white background
            alpha = img[:, :, 3] / 255.0
            for c in range(3):
                img[:, :, c] = img[:, :, c] * alpha + 255 * (1 - alpha)
            img = img[:, :, :3]
        
        # Resize to fit cell while maintaining aspect ratio
        h, w = img.shape[:2]
        scale = min(cell_size / w, cell_size / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        if new_w > 0 and new_h > 0:
            resized = cv2.resize(img, (new_w, new_h))
            
            # Calculate position to center in cell
            start_y = row * cell_size + (cell_size - new_h) // 2
            start_x = col * cell_size + (cell_size - new_w) // 2
            
            # Place in grid
            grid[start_y:start_y + new_h, start_x:start_x + new_w] = resized
            
            # Add border
            cv2.rectangle(grid, 
                         (col * cell_size, row * cell_size),
                         ((col + 1) * cell_size - 1, (row + 1) * cell_size - 1),
                         (200, 200, 200), 1)
            
            # Add text
            text = f"{idx + 1:02d}"
            cv2.putText(grid, text,
                       (col * cell_size + 5, row * cell_size + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Save grid
    cv2.imwrite(output_path, grid)
    console.print(f"[green]Grid saved: {output_path}[/green]")


if __name__ == "__main__":
    objects_dir = "output/extracted_objects"
    output_path = "output/visualizations/objects_grid.jpg"
    
    create_grid_visualization(objects_dir, output_path)