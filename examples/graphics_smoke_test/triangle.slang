// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Vertex and fragment shader for the graphics-pipeline smoke test.
//
// The corners are NDC values that are exact binary fractions. On a 64-pixel
// target each one is a multiple of 1/16 pixel, so the rasterizer's fixed-point
// snapping moves no edge and the CPU coverage reference is exact. The fragment
// color is constant, so the output is a pure coverage mask.

struct VSOutput
{
    float4 position : SV_Position;
};

static const float2 kCorners[3] = {
    float2(-0.7734375, -0.828125),
    float2( 0.8359375, -0.625),
    float2(-0.328125,   0.78125),
};

[shader("vertex")]
VSOutput vsMain(uint vertexID : SV_VertexID)
{
    VSOutput output;
    output.position = float4(kCorners[vertexID], 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 fsMain() : SV_Target
{
    return float4(0.25, 0.5, 0.75, 1.0);
}
