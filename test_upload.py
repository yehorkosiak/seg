#!/usr/bin/env python3
"""
Test the YOLOE web interface upload functionality using Playwright.
"""

from playwright.sync_api import sync_playwright
import time
import os

def test_upload_functionality():
    """Test the upload and detection functionality"""
    
    print("🧪 Testing Upload Functionality...")
    print("=" * 50)
    
    # Check if we have a test image
    test_image = None
    for image_path in [
        "/Users/treytrusko/Downloads/Kitchen Room Scan 1.jpg",
        "output/IMG_8123_detected.jpg",
        "output/Kitchen Room Scan 1_detected.jpg"
    ]:
        if os.path.exists(image_path):
            test_image = image_path
            break
    
    if not test_image:
        print("❌ No test image found. Creating a simple test image...")
        # Create a simple test image
        from PIL import Image
        import numpy as np
        
        # Create a simple test image with some objects
        img = Image.new('RGB', (800, 600), color='lightblue')
        img.save('test_image.jpg')
        test_image = 'test_image.jpg'
        print(f"✅ Created test image: {test_image}")
    else:
        print(f"✅ Using test image: {test_image}")
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()
        
        # Set up console logging
        def log_console(msg):
            if msg.type in ['error', 'warning']:
                print(f"🖥️  Console [{msg.type}]: {msg.text}")
        
        page.on("console", log_console)
        
        try:
            print("📍 Navigating to upload page...")
            page.goto("http://localhost:5001", wait_until="domcontentloaded")
            time.sleep(1)
            
            print("📤 Testing file upload...")
            
            # Upload file
            file_input = page.query_selector("#fileInput")
            if file_input:
                print(f"   Uploading: {test_image}")
                file_input.set_input_files(test_image)
                time.sleep(2)
                
                # Check if preview appears
                preview = page.query_selector("#imagePreview")
                if preview and preview.is_visible():
                    print("✅ Image preview appeared")
                else:
                    print("❌ Image preview not visible")
                
                # Check if process button is enabled
                process_btn = page.query_selector("#processBtn")
                if process_btn:
                    is_disabled = process_btn.get_attribute("disabled")
                    if is_disabled is None:
                        print("✅ Process button enabled")
                        
                        # Set confidence to a lower value for more detections
                        print("🎚️  Setting confidence to 0.1...")
                        confidence_slider = page.query_selector("#confidenceSlider")
                        if confidence_slider:
                            confidence_slider.fill("0.1")
                            time.sleep(0.5)
                        
                        print("⚙️  Clicking process button...")
                        process_btn.click()
                        
                        # Wait for processing
                        print("⏳ Waiting for processing...")
                        
                        # Wait for either success or error
                        try:
                            # Wait for either redirect to viewer or error message
                            page.wait_for_url("**/viewer", timeout=30000)  # 30 second timeout
                            print("✅ Redirected to viewer page!")
                            
                            # Take screenshot of viewer
                            time.sleep(3)  # Wait for page to load
                            page.screenshot(path="viewer_screenshot.png")
                            print("📸 Viewer screenshot saved as: viewer_screenshot.png")
                            
                            # Check if viewer loaded properly
                            main_image = page.query_selector("#mainImage")
                            if main_image:
                                print("✅ Main image found in viewer")
                            else:
                                print("❌ Main image not found in viewer")
                            
                            # Check sidebar
                            objects_list = page.query_selector("#objectsList")
                            if objects_list:
                                print("✅ Objects list found")
                            else:
                                print("❌ Objects list not found")
                                
                        except Exception as e:
                            print(f"⚠️  Processing timeout or error: {e}")
                            
                            # Check for error messages
                            error_element = page.query_selector("#error")
                            if error_element and error_element.is_visible():
                                error_text = error_element.text_content()
                                print(f"❌ Error message: {error_text}")
                            
                    else:
                        print("❌ Process button still disabled")
                else:
                    print("❌ Process button not found")
            else:
                print("❌ File input not found")
                
        except Exception as e:
            print(f"❌ Error during testing: {e}")
            
        finally:
            print("🔍 Keeping browser open for inspection...")
            time.sleep(15)  # Keep open longer for inspection
            browser.close()

if __name__ == "__main__":
    test_upload_functionality()