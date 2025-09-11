#!/bin/bash
# MCP Servers Setup for SegmentationPH Project

echo "🚀 Setting up MCP servers for SegmentationPH..."

# Sequential Thinking - For complex analysis workflows
claude mcp add-json sequential-thinking '{"command": "npx", "args": ["@modelcontextprotocol/server-sequential-thinking"]}'

# Context7 - For computer vision library documentation
claude mcp add-json context7 '{"command": "npx", "args": ["@upstash/context7-mcp"]}'

# Playwright - For testing web interfaces  
claude mcp add-json playwright '{"command": "npx", "args": ["@playwright/mcp"]}'

# Magic - For UI component generation (requires API key)
# Get your API key from: https://21st.dev/magic
# Then run: claude mcp add-json magic '{"command": "npx", "args": ["-y", "@21st-dev/magic@latest", "API_KEY=YOUR_API_KEY_HERE"]}'

echo "✅ Core MCP servers configured!"
echo "📋 Verify setup:"
echo "   claude mcp list"
echo ""
echo "🔑 To add Magic server:"
echo "   1. Get API key: https://21st.dev/magic"
echo "   2. Run: claude mcp add-json magic '{\"command\": \"npx\", \"args\": [\"-y\", \"@21st-dev/magic@latest\", \"API_KEY=YOUR_KEY\"]}'"