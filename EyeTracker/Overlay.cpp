#include "Overlay.h"
#include "Constants.h"
#include <mutex>
#include <vector>

static std::atomic<int> gGazeX{ -1000 };
static std::atomic<int> gGazeY{ -1000 };
static HBRUSH bgBrush = CreateSolidBrush(TRANSPARENT_COLOR);
static HBRUSH redBrush = CreateSolidBrush(RGB(255, 0, 0));

static std::mutex calibrationDotsMutex;
static std::vector<CalibrationDot> calibrationDots;
static int calibrationActiveDot = -1;

static std::mutex calibrationTextMutex;
static std::string calibrationText;
static bool calibrationTextExpires = false;
static std::chrono::steady_clock::time_point calibrationTextExpiry;

void SetGazePoint(int x, int y) 
{
	gGazeX.store(x);
	gGazeY.store(y);
}

void PaintGazeMarker(HDC hdc, RECT clientRect) 
{
    //int centerX = (rect.right - rect.left) / 2;
    //int centerY = (rect.bottom - rect.top) / 2;
    //int radius = 10;

	int x = gGazeX.load();
	int y = gGazeY.load();
	int radius = 20;

    // crveni kruzic
    HBRUSH oldBrush = (HBRUSH)SelectObject(hdc, redBrush);

    //HPEN redPen = (HPEN)CreatePen(PS_SOLID, 3, RGB(255, 0, 0));
    //HPEN oldPen = (HPEN)SelectObject(hdc, redPen);

    Ellipse(hdc, x - radius, y - radius, x + radius, y + radius);

    SelectObject(hdc, oldBrush);
    //SelectObject(hdc, oldPen);
    //DeleteObject(redPen);
}

void PaintBackground(HDC hdc, RECT clientRect) 
{
    FillRect(hdc, &clientRect, bgBrush);
}

void CleanupOverlay() 
{
    DeleteObject(redBrush);
    DeleteObject(bgBrush);
}

void SetCalibrationDots(const std::vector<CalibrationDot>& dots, int activeIndex)
{
    std::lock_guard<std::mutex> lock(calibrationDotsMutex);
    calibrationDots = dots;
    calibrationActiveDot = activeIndex;
}

void SetOverlayText(const std::string& text, int durationMs)
{
    std::lock_guard<std::mutex> lock(calibrationTextMutex);
    calibrationText = text;
    calibrationTextExpires = durationMs > 0;
    if (calibrationTextExpires)
        calibrationTextExpiry = std::chrono::steady_clock::now() + std::chrono::milliseconds(durationMs);
}

void PaintCalibration(HDC hdc, RECT clientRect)
{
    std::vector<CalibrationDot> dots;
    int activeDot;
    {
        std::lock_guard<std::mutex> lock(calibrationDotsMutex);
        dots = calibrationDots;
        activeDot = calibrationActiveDot;
    }

    if (!dots.empty())
    {
        HBRUSH yellow = CreateSolidBrush(RGB(150, 150, 50));
        HBRUSH green = CreateSolidBrush(RGB(25, 255, 25));
        HPEN oldPen = (HPEN)SelectObject(hdc, GetStockObject(NULL_PEN));
        const int radius = 18;

        for (int i = 0; i < static_cast<int>(dots.size()); i++)
        {
            HBRUSH oldBrush = (HBRUSH)SelectObject(hdc, (i == activeDot) ? green : yellow);
            int rad = (i == activeDot) ? radius + 10 : radius;
            Ellipse(hdc, dots[i].x - rad, dots[i].y - rad,
                        dots[i].x + rad, dots[i].y + rad);
            SelectObject(hdc, oldBrush);
        }
        SelectObject(hdc, oldPen);
        DeleteObject(yellow);
        DeleteObject(green);
    }

    std::string text;
    //da capture thread ne mora da ceka UI thread, lock se otkljuca kad izadje iz scope-a
    {   
        std::lock_guard<std::mutex> lock(calibrationTextMutex);
        if (calibrationTextExpires && std::chrono::steady_clock::now() > calibrationTextExpiry)
            calibrationText.clear();
        text = calibrationText;
    }

    if (!text.empty()) 
    {
        HFONT font = CreateFontA(32, 0, 0, 0, 
                    FW_BOLD, 
                    FALSE, 
                    FALSE, 
                    FALSE, 
                    DEFAULT_CHARSET,
                    OUT_DEFAULT_PRECIS,     
                    CLIP_DEFAULT_PRECIS, 
                    ANTIALIASED_QUALITY, 
                    DEFAULT_PITCH, 
                    "Segoe UI"
        );
        HFONT oldFont = (HFONT)SelectObject(hdc, font);
        SetBkMode(hdc, TRANSPARENT);
        RECT r = clientRect;
        r.top = 10;
        SetTextColor(hdc, RGB(15, 15, 15));
        for (int dy = -2; dy <= 2; dy += 2)
        {
            for (int dx = -2; dx <= 2; dx += 2)
            {
                if (dx == 0 && dy == 0)
                    continue;
                RECT shifted = r;
                OffsetRect(&shifted, dx, dy);
                DrawTextA(hdc, text.c_str(), -1, &shifted, DT_CENTER | DT_TOP | DT_WORDBREAK);
            }
        }
        SetTextColor(hdc, RGB(0, 220, 255));
        DrawTextA(hdc, text.c_str(), -1, &r, DT_CENTER | DT_TOP | DT_WORDBREAK);
        SelectObject(hdc, oldFont);
        DeleteObject(font);
    }
}

void ClearCalibrationDots()
{
    std::lock_guard<std::mutex> lock(calibrationDotsMutex);
    calibrationDots.clear();
    calibrationActiveDot = -1;
}