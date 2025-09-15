#!/usr/bin/env python3
"""
Quick test to check if classification is working
"""
import os
import sys
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Add current directory to path
sys.path.insert(0, '.')

# Test the classification function
def test_classification():
    print("Testing classification function...")
    
    # Check if API key is available
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ No OpenAI API key found")
        return
    
    print(f"✅ API key found: {api_key[:10]}...")
    
    # Import and test classification function
    try:
        from openai import OpenAI
        vision_client = OpenAI(api_key=api_key, timeout=30)
        print("✅ OpenAI client created successfully")
        
        # Test with simple objects
        test_objects = ["dishwasher", "kitchen cabinet", "soap dispenser", "cutting board"]
        print(f"🧪 Testing classification with: {test_objects}")
        
        # Import classification function from web app
        import importlib.util
        spec = importlib.util.spec_from_file_location("web_app", "web_app_cropped.py")
        web_app = importlib.util.module_from_spec(spec)
        
        # Mock the vision_client global
        web_app.vision_client = vision_client
        
        # Call classification function
        classifications = web_app.classify_objects(test_objects)
        
        print(f"📊 Classification results:")
        for obj_name, classification in classifications.items():
            print(f"  {obj_name}: {classification}")
            
        if not classifications:
            print("❌ No classifications returned")
        else:
            print(f"✅ Got {len(classifications)} classifications")
            
    except Exception as e:
        print(f"❌ Error testing classification: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_classification()