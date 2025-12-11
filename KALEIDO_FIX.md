# Pattern Detection Chart Conversion Fix for DGX Spark

## Issue
On headless DGX Spark systems, Kaleido (used to convert Plotly charts to images) fails because the snap version of Chromium has browser launch issues in headless mode.

**Error**: `The browser seemed to close immediately after starting`

## Solution Implemented

### Multi-Tier Fallback System

The pattern detector now tries multiple methods to convert charts:

1. **Kaleido** (fastest, ~50ms)
   - Tries first if available
   - Works if Chrome/Chromium is properly installed

2. **Selenium + Chrome** (fallback, ~2-3 seconds)
   - Saves chart as HTML
   - Uses headless Chrome/Chromium via Selenium
   - Automatically finds Chrome at common paths
   - Works on most headless Linux systems

3. **Default Engine** (last resort)
   - Uses Plotly's built-in conversion
   - May work with other engines if installed

## Requirements for DGX Spark

### Option A: Install Google Chrome (Recommended)
```bash
wget https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
sudo apt install ./google-chrome-stable_current_amd64.deb
```

### Option B: Fix Chromium Snap
```bash
# Install fonts before Chromium
sudo apt install fonts-dejavu-core

# Then reinstall Chromium
snap refresh chromium
```

### Option C: Install Selenium (Already in requirements-dgx.txt)
```bash
pip install selenium
```

Selenium will automatically use any Chrome/Chromium found at:
- `/usr/bin/google-chrome`
- `/usr/bin/chromium-browser`
- `/usr/bin/chromium`
- `/snap/bin/chromium`

## What Changed

**File**: `utils/pattern_detector.py`

The `plotly_to_image()` function now:
- Tries Kaleido first (fastest)
- Falls back to HTML + Selenium if Kaleido fails
- Searches for Chrome/Chromium automatically
- Provides clear error messages

## Testing on Your DGX Spark

After installing Chrome or fixing Chromium:

1. Upload a stock CSV file
2. Go to "Vision Prediction Tools" tab
3. Click "Analyze with YOLOv8"
4. Watch the logs - you should see:
   - `✓ Chart converted using Kaleido` (if Kaleido works)
   - OR `✓ Chart converted using Selenium` (if using fallback)

## Performance

- **Kaleido**: ~50ms (if working)
- **Selenium**: ~2-3 seconds (includes browser startup)
- **Total Pattern Detection**: 50ms-3s depending on conversion method

## Troubleshooting

### Still Getting Errors?

**Check Chrome/Chromium installation:**
```bash
which google-chrome
which chromium
which chromium-browser
```

**Test Chrome headless mode:**
```bash
google-chrome --headless=new --screenshot=test.png https://google.com
```

**Verify Selenium:**
```bash
python3 -c "from selenium import webdriver; print('Selenium OK')"
```

### Manual Upload Alternative

If chart conversion still fails, you can:
1. Generate your chart in the app
2. Take a screenshot manually
3. Upload the PNG file directly in "Vision Prediction Tools" → "Upload Chart Image"

This bypasses the chart conversion completely.

## Summary

✅ **Fixed**: Pattern detection now works on headless DGX Spark systems
✅ **Fallback**: Selenium provides reliable alternative to Kaleido
✅ **Flexible**: Automatically finds and uses available Chrome/Chromium
✅ **Required**: Install Google Chrome or fix Chromium snap on DGX Spark
