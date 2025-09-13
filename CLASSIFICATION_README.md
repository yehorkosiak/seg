# Hierarchical Category Classification System

**SegmentationPH v2.0** features a simple, cost-effective category classification system that automatically categorizes detected objects into hierarchical categories and determines if they are **Personal** items (owned by individuals) or **Structural** items (part of the house/building).

## 🎯 Overview

The classification system uses a streamlined LLM-based approach:
- **🤖 GPT-4o-mini Classification**: Single API call for batch object classification (~$0.01-0.03 per image)
- **📊 Hierarchical Categories**: 9 parent categories with 60+ specific subcategories
- **⚡ Simple & Reliable**: No complex caching or pattern matching - just works
- **🎨 Web UI Integration**: Built-in filtering and display in the web application

## 🚀 Quick Start

The classification system is integrated directly into the web application. Simply upload an image and objects will be automatically classified.

### Hierarchical Category Structure

**Parent Categories with Subcategories:**
- **appliances** → Dishwasher, Dryer, Microwave, Refrigerator, Stovetop/Oven, Washing Machine, Wine Cabinet, Other
- **electronics** → Audio, Computer, Gaming Console, Smart Device, TV, Other  
- **equipment** → Energy, HVAC, Pool/Spa, Workout, Other
- **furniture** → Decor, Indoor, Outdoor, Other
- **safety** → Home Security, Leak Detector, Smoke Detector, Other
- **structure** → Cabinetry, Countertop, Door, Flooring, Lighting, Paint, Plumbing, Roofing, Window, Other
- **tools** → Cleaning, Lawn & Garden, Power Tool, Other
- **valuables** → Antique, Artwork, China, Collectable, Firearm, Jewelry, Musical Instrument, Sports Gear, Other
- **vehicles** → Camper, Car, Motorcycle, Truck, Van, Other
- **other** → Miscellaneous

### Classification Types
- **Personal**: Items typically owned/used by individuals (phones, computers, artwork, jewelry, sports gear)
- **Structural**: Items that belong to/are part of the house (built-in appliances, HVAC, plumbing, lighting, flooring)

## 🔧 Technical Implementation

The classification system is implemented in `web_app_cropped.py` with the `classify_objects()` function that:

1. Takes a list of object names from GPT Vision enhancement
2. Sends them to GPT-4o-mini with a structured prompt containing all categories
3. Returns hierarchical classification data for each object
4. Integrates results into the web application display

### API Response Format

```json
{
  "parent_category": "appliances",
  "subcategory": "Dishwasher", 
  "category": "appliances → Dishwasher",
  "classification": "Structural"
}
```

## 🌐 Web Application Features

- **Hierarchical Display**: Categories show as "parent → subcategory" format
- **Advanced Filtering**: Filter by parent categories (Appliances, Electronics, Furniture, Tools, Vehicles)
- **Classification Filtering**: Filter by Personal vs Structural items
- **Sorting Options**: Sort by category, classification, name, or confidence
- **Statistics**: View counts by classification type

## 💰 Cost & Performance

- **Ultra Low Cost**: ~$0.01-0.03 per image (batch classification)
- **Fast Processing**: Single API call for all objects in an image
- **High Accuracy**: GPT-4o-mini provides reliable categorization
- **No Infrastructure**: No additional databases or services required

## 🔄 Development History

This system evolved from an initially complex pattern-matching + LLM hybrid approach to the current streamlined LLM-only implementation for:
- ✅ Simplified maintenance and debugging
- ✅ Consistent categorization quality  
- ✅ Minimal infrastructure requirements
- ✅ Cost-effective operation at scale

The simple approach proved more reliable and maintainable than complex pattern matching systems.