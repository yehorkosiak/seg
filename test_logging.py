#!/usr/bin/env python3
"""
Test script to upload an image and capture the enhanced logging output
"""
import time
import requests
import sys

def test_upload():
    """Test image upload with a sample image"""
    try:
        # Use an existing uploaded image
        image_path = "uploads/55d9e4fe-8c50-4b21-afe0-ad7eca219304.jpg"
        
        print(f"Testing upload with: {image_path}")
        
        # Upload the image
        with open(image_path, 'rb') as f:
            files = {'image': ('test.jpg', f, 'image/jpeg')}
            data = {'confidence': 0.1}  # Low confidence to trigger more vision analysis
            
            response = requests.post('http://127.0.0.1:5003/upload', files=files, data=data)
            
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Upload successful!")
            print(f"File ID: {result.get('file_id')}")
            print(f"Total objects: {result.get('total_objects')}")
            print(f"Vision enabled: {result.get('vision_enabled')}")
            print(f"Vision complete: {result.get('vision_complete')}")
            print(f"Estimated cost: ${result.get('estimated_cost', 0):.4f}")
            
            # Get detailed results
            if result.get('file_id'):
                time.sleep(1)  # Give it a moment
                results_response = requests.get(f"http://127.0.0.1:5003/api/results/{result['file_id']}")
                if results_response.status_code == 200:
                    results = results_response.json()
                    print(f"\n📊 Detailed Results:")
                    print(f"Objects processed: {len(results.get('objects', []))}")
                    
                    vision_enhanced = 0
                    yoloe_only = 0
                    
                    for obj in results.get('objects', []):
                        vision_desc = obj.get('vision_description')
                        has_vision = vision_desc is not None and vision_desc != ""
                        is_failure = has_vision and vision_desc.startswith('[')
                        
                        if has_vision and not is_failure:
                            status = "GPT Enhanced"
                            vision_enhanced += 1
                        else:
                            status = "YOLOE Only"
                            yoloe_only += 1
                        
                        enhanced_name = obj.get('enhanced_name') or obj.get('class_name', 'unknown')
                        
                        print(f"  - Object {obj.get('id')}: {enhanced_name} ({obj.get('confidence', 0):.2f}) -> {status}")
                        
                        if is_failure:
                            print(f"    Failure reason: {vision_desc}")
                        elif has_vision and obj.get('enhanced_name'):
                            print(f"    ✅ Enhanced: {obj.get('enhanced_name')} ({obj.get('category', 'N/A')})")
                        elif not has_vision:
                            print(f"    ⚠️  No vision description field")
                    
                    print(f"\n📈 Summary: {vision_enhanced} GPT Enhanced, {yoloe_only} YOLOE Only")
                    
                    return True
                else:
                    print(f"❌ Failed to get results: {results_response.status_code}")
            
        else:
            print(f"❌ Upload failed: {response.status_code}")
            print(response.text)
            return False
            
    except Exception as e:
        print(f"💥 Test failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing enhanced logging...")
    success = test_upload()
    sys.exit(0 if success else 1)