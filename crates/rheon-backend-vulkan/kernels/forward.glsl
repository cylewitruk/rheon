// std430 push block shared with dispatch.rs. Physical addresses stay 64 bit.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 64) in;
layout(push_constant, std430) uniform Forward {
    uint64_t ptr[8];
    uint64_t count;
    uint op;
    uint present;
    uint arg[12];
} pc;

#define EACH(i) for (uint64_t i = gl_GlobalInvocationID.x; i < pc.count; i += uint64_t(gl_NumWorkGroups.x) * 64)
