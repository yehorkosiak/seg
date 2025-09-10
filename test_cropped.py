#!/usr/bin/env python3
"""
Test the cropped objects gallery interface.
"""

from playwright.sync_api import sync_playwright
import time

def test_cropped_interface():
    """Test the cropped objects gallery"""
    
    test_image = "/Users/treytrusko/Downloads/Kitchen Room Scan 1.jpg"
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()
        
        try:
            print("✂️ Testing Cropped Objects Interface...")
            print("=" * 50)
            
            # Navigate to upload page
            print("📍 Navigating to upload page...")
            page.goto("http://localhost:5002", wait_until="domcontentloaded")
            time.sleep(1)
            
            # Upload file
            print("📤 Uploading image...")
            file_input = page.query_selector("#fileInput")
            file_input.set_input_files(test_image)
            time.sleep(2)
            
            # Set confidence
            print("🎚️  Setting confidence to 0.1...")
            confidence_slider = page.query_selector("#confidenceSlider")
            confidence_slider.fill("0.1")
            time.sleep(0.5)
            
            # Process
            print("⚙️  Extracting objects...")
            process_btn = page.query_selector("#processBtn")
            process_btn.click()
            
            # Wait for gallery
            print("⏳ Waiting for gallery...")
            page.wait_for_url("**/gallery", timeout=30000)
            time.sleep(3)
            
            # Check results
            object_count = page.query_selector("#objectCount")
            if object_count:
                count_text = object_count.text_content()
                print(f"✅ {count_text}")
            
            # Count object cards
            object_cards = page.query_selector_all(".object-card")
            print(f"📦 Found {len(object_cards)} object cards in gallery")
            
            # Take screenshot
            page.screenshot(path="cropped_gallery.png")
            print("📸 Screenshot saved as: cropped_gallery.png")
            
            print("✅ Test completed successfully!")
            time.sleep(10)  # Keep open for inspection
            
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            browser.close()

if __name__ == "__main__":
    test_cropped_interface()