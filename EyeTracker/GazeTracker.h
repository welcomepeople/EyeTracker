#pragma once
#include "framework.h"

void StartCapture(HWND targetWindow);
void StopCapture();

void ToggleDebugWindow();
bool IsDebugWindowVisible();
void RequestCalibration();