# 🌐 YOLOE Web Interface

Interactive web application for sequential object detection visualization.

## ✨ Features

- **📤 Upload Interface**: Drag & drop or browse to upload images
- **🎯 Live Detection**: Real-time YOLOE processing with confidence control
- **🎬 Sequential Animation**: Watch objects appear one by one with smooth transitions
- **⏱️ Speed Control**: Adjust animation speed from 0.5x to 3x
- **📊 Live Stats**: Progress tracking and object counts
- **📱 Responsive**: Works on desktop, tablet, and mobile
- **🎨 Modern UI**: Dark theme with smooth animations

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch Web Interface
```bash
python run_web.py
```

### 3. Open Browser
Navigate to: **http://localhost:5000**

## 🎮 How to Use

### Upload Page
1. **Upload Image**: Drag & drop or click to browse
2. **Set Confidence**: Adjust threshold (0.01 = more objects, 0.9 = fewer objects)
3. **Process**: Click "Process Image" to run detection

### Viewer Page  
1. **Auto-Play**: Click ▶️ to start sequential object revelation
2. **Speed Control**: Adjust animation speed with the slider
3. **Manual Control**: Click any object in the sidebar to jump to it
4. **Reset**: 🔄 to start over
5. **Progress**: Watch the progress bar and stats update

## 🎨 Interface Features

### Upload Interface
- **Beautiful gradient background**
- **Drag & drop zone** with visual feedback
- **Live image preview**
- **Confidence threshold slider**
- **Real-time validation**

### Visualization Page
- **Dark cinema mode** for focus
- **Original image preservation**
- **Smooth fade-in animations**
- **Interactive object sidebar**
- **Live progress tracking**
- **Mobile-responsive design**

### Animation Features
- **Sequential revelation**: Objects appear one by one
- **Smooth transitions**: 0.8s fade-in effects
- **Speed control**: 0.5x to 3x playback speed
- **Interactive jumping**: Click to skip to any object
- **Progress indicators**: Visual progress bar and percentages

## 🛠️ Technical Details

### Backend (Flask)
- **Image processing**: PIL + OpenCV integration
- **YOLOE integration**: Seamless detection pipeline  
- **Base64 encoding**: Efficient image transfer
- **Error handling**: Robust error management
- **File validation**: Size and type checking

### Frontend (HTML/CSS/JS)
- **Vanilla JavaScript**: No framework dependencies
- **CSS3 animations**: Smooth transitions and effects
- **Responsive design**: Mobile-first approach
- **Modern styling**: CSS Grid and Flexbox
- **Session storage**: Client-side result caching

### File Structure
```
SegmentationPH/
├── web_app.py          # Flask backend
├── run_web.py          # Launcher script
├── templates/
│   ├── index.html      # Upload interface
│   └── viewer.html     # Visualization page
├── uploads/            # Temporary file storage
└── static/             # Static assets (auto-created)
```

## 🔧 Configuration

### Server Settings
- **Host**: `0.0.0.0` (accessible from network)
- **Port**: `5000` (default)
- **Max Upload**: 16MB
- **Debug Mode**: Disabled in production

### Detection Settings
- **Default Confidence**: 0.1 (balanced)
- **Model**: YOLOE-v8-s (prompt-free)
- **Device**: Auto-detect (MPS/CUDA/CPU)

### Animation Settings
- **Default Speed**: 1x
- **Speed Range**: 0.5x - 3x
- **Fade Duration**: 0.8 seconds
- **Base Interval**: 2 seconds

## 🎯 Use Cases

### 🏠 Home Object Discovery
- Upload room photos
- Watch furniture, appliances, and decor get identified
- Perfect for inventory or interior design

### 🍳 Kitchen Analysis  
- Identify all appliances and utensils
- Great for recipe planning or kitchen organization

### 🎨 Art & Design
- Analyze complex scenes
- Educational tool for object recognition

### 📱 Mobile Usage
- Touch-friendly interface
- Optimized for phone screens
- Gesture support for navigation

## 🔍 Advanced Features

### Detection Confidence Control
- **0.01-0.09**: Very sensitive (catches everything)
- **0.1-0.3**: Balanced (recommended)  
- **0.4-0.6**: Conservative (high confidence only)
- **0.7-0.9**: Very selective (only obvious objects)

### Interactive Object List
- **Click to jump**: Skip to any detected object
- **Live highlighting**: Active object indication
- **Confidence scores**: See detection confidence
- **Bounding box info**: Coordinate details

### Progress Tracking
- **Visual progress bar**: See completion percentage
- **Object counters**: Revealed vs total objects
- **Real-time updates**: Stats update with each reveal

## 🚀 Performance Tips

### For Best Results
- **Use good lighting**: Well-lit images detect better
- **Avoid blurry images**: Sharp images work best
- **Optimal size**: 1024x768 to 2048x1536 pixels
- **Clear subjects**: Distinct objects detect better

### Speed Optimization
- **Lower confidence**: Faster processing, more objects
- **Smaller images**: Faster upload and processing
- **Modern browser**: Better animation performance

## 🎉 Example Workflow

1. **📸 Take/Select Photo**: Choose a room or scene photo
2. **⬆️ Upload**: Drag image to upload area
3. **🎚️ Adjust**: Set confidence threshold (try 0.1)
4. **⚙️ Process**: Click process and wait for detection
5. **▶️ Watch**: Click play to see objects appear sequentially
6. **🎮 Interact**: Control speed, jump to objects, reset as needed
7. **🔄 Repeat**: Go back to try different images or settings

Perfect for exploring object detection in an engaging, visual way! 🎯✨