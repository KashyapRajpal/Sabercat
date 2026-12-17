// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "gizmo_draw.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace sabercat::studio
{

namespace
{

// Axis colors: X red, Y green, Z blue. The neutral color is for the center and the view ring.
constexpr ImU32 kRed = IM_COL32(235, 75, 75, 255);
constexpr ImU32 kGreen = IM_COL32(95, 205, 95, 255);
constexpr ImU32 kBlue = IM_COL32(85, 135, 255, 255);
constexpr ImU32 kNeutral = IM_COL32(235, 235, 235, 255);
constexpr ImU32 kGrayBase = IM_COL32(140, 140, 140, 255);
// Arrowhead and square size, as a fraction of the handle radius in window pixels.
constexpr double kHeadFraction = 0.14;
constexpr int kDiscSegments = 24;
// Light icons, in window pixels at DPI 1 (scaled by the DPI scale where used).
constexpr double kLightRingPx = 7.0;
constexpr double kLightArrowPx = 44.0;
constexpr double kLightArrowHeadPx = 9.0;
constexpr double kLightDotPx = 2.5;

// The same color with a different alpha (ImGui packs alpha in the top byte).
ImU32 withAlpha(ImU32 color, int alpha)
{
    return (color & 0x00FFFFFFu) | (static_cast<ImU32>(alpha) << 24);
}

// The color halfway to white, alpha kept: the hovered and active highlight.
ImU32 brighten(ImU32 color)
{
    ImU32 out = color & 0xFF000000u;
    for (int shift = 0; shift < 24; shift += 8)
    {
        const ImU32 channel = (color >> shift) & 0xFFu;
        out |= (channel + (255u - channel) / 2u) << shift;
    }
    return out;
}

// The stroke color of a handle: the axis it moves, turns or scales along. A plane takes the
// color of its normal (XY is blue, YZ red, ZX green). The center and the view ring are neutral.
ImU32 handleColor(GizmoHandle handle)
{
    switch (handle)
    {
    case GizmoHandle::MoveAxisX:
    case GizmoHandle::RotateRingX:
    case GizmoHandle::ScaleAxisX:
    case GizmoHandle::MovePlaneYZ:
        return kRed;
    case GizmoHandle::MoveAxisY:
    case GizmoHandle::RotateRingY:
    case GizmoHandle::ScaleAxisY:
    case GizmoHandle::MovePlaneZX:
        return kGreen;
    case GizmoHandle::MoveAxisZ:
    case GizmoHandle::RotateRingZ:
    case GizmoHandle::ScaleAxisZ:
    case GizmoHandle::MovePlaneXY:
        return kBlue;
    default:
        return kNeutral;
    }
}

struct ShapeStyle
{
    ImU32 stroke = 0;
    ImU32 fill = 0;
    float thickness = 2.0f;
};

ShapeStyle styleOf(GizmoHandle handle, bool locked, bool highlighted)
{
    const bool plane = handle == GizmoHandle::MovePlaneXY || handle == GizmoHandle::MovePlaneYZ
                       || handle == GizmoHandle::MovePlaneZX;
    const bool centerDisc = handle == GizmoHandle::MoveCenter || handle == GizmoHandle::ScaleCenter;
    const bool trackball = handle == GizmoHandle::RotateTrackball;

    ImU32 color = locked ? withAlpha(kGrayBase, 170) : handleColor(handle);
    if (highlighted)
    {
        color = brighten(color);
    }
    int fillAlpha = 0;
    if (plane)
    {
        fillAlpha = 70;
    }
    else if (centerDisc)
    {
        fillAlpha = 110;
    }
    else if (trackball)
    {
        fillAlpha = 45;
    }

    ShapeStyle style;
    style.stroke = color;
    style.fill = withAlpha(color, fillAlpha);
    style.thickness = highlighted ? 3.5f : 2.0f;
    return style;
}

// A window-pixel point from a framebuffer-pixel point.
ImVec2 toWindow(const glm::dvec2 & pixel, double dpi)
{
    return ImVec2(static_cast<float>(pixel.x / dpi), static_cast<float>(pixel.y / dpi));
}

// The arrowhead of an axis move, or the square end of an axis scale, at the tip of a segment.
void drawSegmentTip(ImDrawList * draw, GizmoHandle handle, ImVec2 from, ImVec2 tip, float head, ImU32 color)
{
    const float dx = tip.x - from.x;
    const float dy = tip.y - from.y;
    const float length = std::sqrt(dx * dx + dy * dy);
    if (!(length > 1.0f))
    {
        return; // a segment seen end-on has no direction to draw a tip along
    }
    const float ux = dx / length;
    const float uy = dy / length;
    if (handle == GizmoHandle::ScaleAxisX || handle == GizmoHandle::ScaleAxisY
        || handle == GizmoHandle::ScaleAxisZ)
    {
        const float half = 0.5f * head;
        draw->AddRectFilled(ImVec2(tip.x - half, tip.y - half), ImVec2(tip.x + half, tip.y + half), color);
        return;
    }
    const ImVec2 base(tip.x - ux * head, tip.y - uy * head);
    const float nx = -uy * 0.5f * head;
    const float ny = ux * 0.5f * head;
    draw->AddTriangleFilled(tip, ImVec2(base.x + nx, base.y + ny), ImVec2(base.x - nx, base.y - ny), color);
}

void drawShape(ImDrawList * draw, const GizmoShape & shape, const ShapeStyle & style, float head, double dpi)
{
    switch (shape.kind)
    {
    case GizmoShapeKind::Segment:
    {
        const ImVec2 from = toWindow(shape.points[0], dpi);
        const ImVec2 tip = toWindow(shape.points[1], dpi);
        draw->AddLine(from, tip, style.stroke, style.thickness);
        drawSegmentTip(draw, shape.handle, from, tip, head, style.stroke);
        break;
    }
    case GizmoShapeKind::Quad:
    {
        if (shape.count < 4)
        {
            break;
        }
        const ImVec2 c0 = toWindow(shape.points[0], dpi);
        const ImVec2 c1 = toWindow(shape.points[1], dpi);
        const ImVec2 c2 = toWindow(shape.points[2], dpi);
        const ImVec2 c3 = toWindow(shape.points[3], dpi);
        draw->AddQuadFilled(c0, c1, c2, c3, style.fill);
        draw->AddQuad(c0, c1, c2, c3, style.stroke, style.thickness);
        break;
    }
    case GizmoShapeKind::Disc:
    {
        const ImVec2 center = toWindow(shape.points[0], dpi);
        const float radius = static_cast<float>(shape.radiusPx / dpi);
        draw->AddCircleFilled(center, radius, style.fill, kDiscSegments);
        draw->AddCircle(center, radius, style.stroke, kDiscSegments, style.thickness);
        break;
    }
    case GizmoShapeKind::Ring:
    {
        ImVec2 points[kGizmoRingSegments + 1];
        const int count = std::min(static_cast<int>(shape.count), kGizmoRingSegments + 1);
        for (int i = 0; i < count; ++i)
        {
            points[i] = toWindow(shape.points[i], dpi);
        }
        draw->AddPolyline(points, count, style.stroke, ImDrawFlags_Closed, style.thickness);
        break;
    }
    }
}

bool isAxisMove(GizmoHandle handle)
{
    return handle == GizmoHandle::MoveAxisX || handle == GizmoHandle::MoveAxisY
           || handle == GizmoHandle::MoveAxisZ;
}

// The readout of an active handle: a distance in scene units, an angle in degrees, or a
// scale factor. Empty for no handle.
void formatReadout(GizmoHandle handle, const GizmoDelta & delta, char (&text)[64])
{
    text[0] = '\0';
    if (handle == GizmoHandle::None)
    {
        return;
    }
    switch (gizmoModeOf(handle))
    {
    case GizmoMode::Move:
        if (isAxisMove(handle))
        {
            std::snprintf(text, sizeof(text), "%+.3f scene units", delta.distance);
        }
        else
        {
            std::snprintf(text, sizeof(text), "%.3f scene units", delta.distance);
        }
        break;
    case GizmoMode::Rotate:
        std::snprintf(text, sizeof(text), "%+.1f deg", delta.angleDeg);
        break;
    case GizmoMode::Scale:
        std::snprintf(text, sizeof(text), "x%.4f", delta.factor);
        break;
    }
}

void drawReadout(ImDrawList * draw, GizmoHandle handle, const GizmoDelta & delta)
{
    char text[64];
    formatReadout(handle, delta, text);
    if (text[0] == '\0')
    {
        return;
    }
    const ImVec2 mouse = ImGui::GetMousePos();
    const ImVec2 origin(mouse.x + 18.0f, mouse.y + 18.0f);
    const ImVec2 size = ImGui::CalcTextSize(text);
    draw->AddRectFilled(ImVec2(origin.x - 4.0f, origin.y - 2.0f),
                        ImVec2(origin.x + size.x + 4.0f, origin.y + size.y + 2.0f),
                        IM_COL32(0, 0, 0, 170), 3.0f);
    draw->AddText(origin, IM_COL32(255, 255, 255, 255), text);
}

} // namespace

void drawGizmo(const GizmoDrawRequest & request)
{
    GizmoLayout layout;
    if (!buildGizmoLayout(request.frame, request.mode, request.camera, layout))
    {
        return; // the pivot is behind the camera: no gizmo
    }
    ImDrawList * draw = ImGui::GetBackgroundDrawList();
    const double dpi = request.camera.dpiScale;
    const float head = static_cast<float>(kHeadFraction * request.frame.radiusPx / dpi);

    const GizmoHandle highlighted = request.locked ? GizmoHandle::None : request.highlighted;
    for (uint8_t i = 0; i < layout.count; ++i)
    {
        const GizmoShape & shape = layout.shapes[i];
        if (request.dragging && shape.handle != request.highlighted)
        {
            continue; // a drag shows only its own handle
        }
        const bool hot = highlighted != GizmoHandle::None && shape.handle == highlighted;
        drawShape(draw, shape, styleOf(shape.handle, request.locked, hot), head, dpi);
    }

    if (request.dragging && request.delta != nullptr && !request.locked)
    {
        drawReadout(draw, request.highlighted, *request.delta);
    }
}

void drawLightIcon(const GizmoCamera & camera, const LightIconRequest & request)
{
    glm::dvec2 pixel(0.0);
    double depth = 0.0;
    if (!gizmoProject(camera, request.position, pixel, depth))
    {
        return;
    }
    ImDrawList * draw = ImGui::GetBackgroundDrawList();
    const double dpi = camera.dpiScale;
    const ImU32 color = request.selected ? IM_COL32(255, 214, 92, 255) : IM_COL32(255, 240, 200, 220);
    const float thickness = request.selected ? 3.0f : 1.5f;
    const ImVec2 anchor = toWindow(pixel, dpi);

    if (!request.directional)
    {
        draw->AddCircle(anchor, static_cast<float>(kLightRingPx), color, kDiscSegments, thickness);
        return;
    }

    // The arrow's screen direction is the projected direction of a world step that spans the arrow
    // length at the anchor's depth (projection scales by fy / depth).
    draw->AddCircleFilled(anchor, static_cast<float>(kLightDotPx), color, kDiscSegments);
    const double lengthPx = kLightArrowPx * dpi;
    const double step = lengthPx * depth / camera.fy;
    glm::dvec2 tipPixel(0.0);
    double tipDepth = 0.0;
    if (!gizmoProject(camera, request.position + request.direction * step, tipPixel, tipDepth))
    {
        return;
    }
    const glm::dvec2 offset = tipPixel - pixel;
    const double offsetLength = glm::length(offset);
    if (!(offsetLength > 1e-6))
    {
        return; // the direction points at the camera: the dot alone shows the light
    }
    const glm::dvec2 dir = offset / offsetLength;
    const glm::dvec2 tip = pixel + dir * lengthPx;
    const double headPx = kLightArrowHeadPx * dpi;
    const glm::dvec2 base = tip - dir * headPx;
    const glm::dvec2 side = glm::dvec2(-dir.y, dir.x) * (0.5 * headPx);
    draw->AddLine(anchor, toWindow(tip, dpi), color, thickness);
    draw->AddTriangleFilled(toWindow(tip, dpi), toWindow(base + side, dpi), toWindow(base - side, dpi), color);
}

} // namespace sabercat::studio
