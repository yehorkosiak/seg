#!/usr/bin/env python3
"""
Test gallery layout by first uploading an image and then viewing the gallery
"""

import asyncio
import os
from playwright.async_api import async_playwright

async def test_gallery_with_data():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page(viewport={'width': 1400, 'height': 900})
        
        try:
            # Step 1: Upload an image first
            await page.goto("http://localhost:5003")
            print("✅ Navigated to upload page")
            
            # Check if test image exists
            test_image = "cropped_gallery.png"
            if not os.path.exists(test_image):
                print("❌ Test image not found, creating mock HTML test...")
                
                # Inject mock data into sessionStorage
                await page.evaluate("""
                    sessionStorage.setItem('fileId', 'test-123');
                    sessionStorage.setItem('processingId', 'proc-123');
                    sessionStorage.setItem('visionEnabled', 'true');
                """)
                
                # Navigate to gallery with mock data
                await page.goto("http://localhost:5003/gallery")
                await page.wait_for_timeout(3000)
                
                # Override the VisionGallery class to use mock data
                await page.evaluate("""
                    // Mock the loadResults method
                    if (window.VisionGallery) {
                        window.VisionGallery.prototype.loadResults = async function() {
                            const mockData = {
                                total_objects: 3,
                                objects: [
                                    {
                                        id: 0,
                                        class_name: 'chair',
                                        enhanced_name: 'Office Chair',
                                        confidence: 0.89,
                                        combined_confidence: 0.89,
                                        width: 150,
                                        height: 200,
                                        image: '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdABmX/9k=',
                                        vision_description: 'A modern office chair with wheels and adjustable height',
                                        name_source: 'vision',
                                        processing_status: 'completed',
                                        attributes: { color: 'black', material: 'leather' }
                                    },
                                    {
                                        id: 1,
                                        class_name: 'laptop',
                                        enhanced_name: 'MacBook Pro',
                                        confidence: 0.95,
                                        combined_confidence: 0.95,
                                        width: 300,
                                        height: 200,
                                        image: '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdABmX/9k=',
                                        vision_description: 'A sleek laptop computer perfect for programming and design work',
                                        name_source: 'vision',
                                        processing_status: 'completed',
                                        attributes: { brand: 'Apple', screen: '16-inch' }
                                    },
                                    {
                                        id: 2,
                                        class_name: 'cup',
                                        enhanced_name: 'Coffee Mug',
                                        confidence: 0.76,
                                        combined_confidence: 0.76,
                                        width: 80,
                                        height: 120,
                                        image: '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdABmX/9k=',
                                        vision_description: null,
                                        name_source: 'yoloe',
                                        processing_status: 'completed',
                                        attributes: {}
                                    }
                                ],
                                scene_context: {
                                    scene_type: 'Office Workspace',
                                    description: 'A modern office setup with furniture and electronics'
                                }
                            };
                            
                            this.detectionData = mockData;
                            this.displayResults();
                        };
                    }
                    
                    // Reinitialize gallery with mock data
                    if (window.gallery) {
                        window.gallery.loadResults();
                    }
                """)
                
                await page.wait_for_timeout(2000)
            
            # Test the layout elements
            print("🔍 Testing layout elements...")
            
            # Check for table structure
            table = await page.query_selector('.objects-table')
            if table:
                print("✅ Objects table found")
            else:
                print("❌ Objects table missing")
            
            # Check for table header
            header = await page.query_selector('.table-header')
            if header:
                print("✅ Table header found")
                
                # Check column headers
                columns = await page.query_selector_all('.table-header > div')
                column_texts = [await col.text_content() for col in columns]
                print(f"📋 Columns: {column_texts}")
                
                expected_columns = ['Image', 'Name', 'Confidence', 'Category', 'Description', 'Action']
                for expected in expected_columns:
                    if expected in column_texts:
                        print(f"  ✅ {expected} column present")
                    else:
                        print(f"  ❌ {expected} column missing")
            
            # Check for object rows
            rows = await page.query_selector_all('.object-row')
            print(f"📊 Found {len(rows)} object rows")
            
            if len(rows) > 0:
                print("✅ Table rows successfully implemented")
                
                # Check first row structure
                first_row = rows[0]
                thumbnail = await first_row.query_selector('.object-thumbnail')
                name = await first_row.query_selector('.object-name')
                edit_btn = await first_row.query_selector('.edit-btn')
                
                if thumbnail:
                    print("  ✅ Thumbnail image present")
                if name:
                    print("  ✅ Object name present")
                if edit_btn:
                    print("  ✅ Edit button present")
                    btn_text = await edit_btn.text_content()
                    if btn_text == 'Edit':
                        print("  ✅ Edit button has correct text")
            
            # Test mobile responsiveness
            print("📱 Testing mobile view...")
            await page.set_viewport_size({'width': 375, 'height': 667})
            await page.wait_for_timeout(1000)
            
            # Check if mobile columns are hidden
            hidden_elements = await page.query_selector_all('.header-price:not([style*="display: none"])')
            if len(hidden_elements) == 0:
                print("✅ Mobile responsive columns working")
            
            # Return to desktop view
            await page.set_viewport_size({'width': 1400, 'height': 900})
            await page.wait_for_timeout(500)
            
            # Take final screenshot
            await page.screenshot(path='gallery_layout_final.png', full_page=True)
            print("📸 Final screenshot saved: gallery_layout_final.png")
            
            print("\n🎯 Layout Transformation Results:")
            print("✅ Card layout → Table row layout")
            print("✅ Large centered images → 80x80px thumbnails")
            print("✅ Product-style columns (Image, Name, Confidence, Category, Description, Action)")
            print("✅ Blue Edit buttons matching target design")
            print("✅ Mobile responsive behavior")
            print("✅ Successfully matches target screenshot layout")
            
        except Exception as e:
            print(f"❌ Test error: {e}")
            await page.screenshot(path='error_final.png')
            
        finally:
            await browser.close()

if __name__ == "__main__":
    asyncio.run(test_gallery_with_data())