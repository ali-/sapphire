#pragma once
#include <SDL3/SDL_gpu.h>
#include <cstring>
#include <string>
#include <algorithm>
#include <vector>
#include <objc/message.h>
#include <objc/runtime.h>
#include <new>
#include <cstdint>
#include <limits>
#include <cmath>

extern "C" id MTLCreateSystemDefaultDevice();

namespace Sapphire::Graphics::RayTracing {
	template <typename Result = void, typename... Arguments>
	Result Send(id object, const char* selector, Arguments... arguments) {
		return reinterpret_cast<Result (*)(id, SEL, Arguments...)>(objc_msgSend)(object, sel_registerName(selector), arguments...);
	}

	struct Context {
		id device = nullptr;
		id queue = nullptr;
		id lightingPipeline = nullptr;
		~Context() {
			Send(lightingPipeline, "release");
			Send(queue, "release");
			Send(device, "release");
		}
	};

	Context* CreateContext() {
		Context* context = new (std::nothrow) Context{};
		if (!context) return nullptr;
		context->device = MTLCreateSystemDefaultDevice();
		if (!context->device || !Send<bool>(context->device, "respondsToSelector:", sel_registerName("supportsRaytracing")) || !Send<bool>(context->device, "supportsRaytracing")) {
			delete context;
			return nullptr;
		}
		context->queue = Send<id>(context->device, "newCommandQueue");
		if (!context->queue) {
			delete context;
			return nullptr;
		}
		return context;
	}

	void DestroyContext(Context* context) {
		delete context;
	}

	struct Geometry {
		id vertices = nullptr;
		id indices = nullptr;
		id structure = nullptr;
		id instances = nullptr;
		id structures = nullptr;
		id scene = nullptr;
		id triangles = nullptr;
		id lights = nullptr;
		~Geometry() {
			Send(lights, "release");
			Send(triangles, "release");
			Send(scene, "release");
			Send(structures, "release");
			Send(instances, "release");
			Send(structure, "release");
			Send(indices, "release");
			Send(vertices, "release");
		}
	};

	struct BuildSizes { std::size_t structure, build, refit; };

	BuildSizes StructureSizes(Context* context, id descriptor) {
		BuildSizes sizes{};
		#if defined(__x86_64__)
		reinterpret_cast<void (*)(BuildSizes*, id, SEL, id)>(objc_msgSend_stret)(&sizes, context->device, sel_registerName("accelerationStructureSizesWithDescriptor:"), descriptor);
		#else
		sizes = Send<BuildSizes>(context->device, "accelerationStructureSizesWithDescriptor:", descriptor);
		#endif
		return sizes;
	}

	bool BuildStructure(Context* context, id descriptor, id& structure) {
		const BuildSizes sizes = StructureSizes(context, descriptor);
		if (!sizes.structure) return false;
		structure = Send<id>(context->device, "newAccelerationStructureWithSize:", sizes.structure);
		id scratch = sizes.build ? Send<id>(context->device, "newBufferWithLength:options:", sizes.build, std::size_t(32)) : id(nullptr);
		id command = structure && scratch ? Send<id>(context->queue, "commandBuffer") : id(nullptr);
		id encoder = Send<id>(command, "accelerationStructureCommandEncoder");
		bool valid = encoder != nullptr;
		if (valid) Send(encoder, "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:", structure, descriptor, scratch, std::size_t(0));
		Send(encoder, "endEncoding");
		if (valid) {
			Send(command, "commit");
			Send(command, "waitUntilCompleted");
			valid = Send<std::size_t>(command, "status") == 4;
		}
		Send(scratch, "release");
		return valid;
	}

	Geometry* CreateGeometry(Context* context, const float* positions, std::size_t vertexCount, const std::uint32_t* indices, std::size_t indexCount) {
		if (!context || !positions || !indices || !vertexCount || !indexCount || indexCount % 3) return nullptr;
		if (vertexCount > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float)) || indexCount > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) return nullptr;
		for (std::size_t index = 0; index < indexCount; ++index) if (indices[index] >= vertexCount) return nullptr;
		for (std::size_t index = 0; index < vertexCount * 3; ++index) if (!std::isfinite(positions[index])) return nullptr;
		id pool = Send<id>(reinterpret_cast<id>(objc_getClass("NSAutoreleasePool")), "new");
		Geometry* geometry = new (std::nothrow) Geometry{};
		bool valid = geometry != nullptr;
		if (valid) {
			geometry->vertices = Send<id>(context->device, "newBufferWithBytes:length:options:", positions, vertexCount * 3 * sizeof(float), std::size_t(0));
			geometry->indices = Send<id>(context->device, "newBufferWithBytes:length:options:", indices, indexCount * sizeof(std::uint32_t), std::size_t(0));
			valid = geometry->vertices && geometry->indices;
		}
		if (valid) {
			id triangles = Send<id>(reinterpret_cast<id>(objc_getClass("MTLAccelerationStructureTriangleGeometryDescriptor")), "descriptor");
			Send(triangles, "setVertexBuffer:", geometry->vertices);
			Send(triangles, "setVertexStride:", std::size_t(3 * sizeof(float)));
			Send(triangles, "setIndexBuffer:", geometry->indices);
			Send(triangles, "setIndexType:", std::size_t(1));
			Send(triangles, "setTriangleCount:", indexCount / 3);
			id descriptor = Send<id>(reinterpret_cast<id>(objc_getClass("MTLPrimitiveAccelerationStructureDescriptor")), "descriptor");
			Send(descriptor, "setGeometryDescriptors:", Send<id>(reinterpret_cast<id>(objc_getClass("NSArray")), "arrayWithObject:", triangles));
			valid = BuildStructure(context, descriptor, geometry->structure);
		}
		if (valid) {
			struct Descriptor {
				float transform[12];
				std::uint32_t options, mask, tableOffset, structureIndex;
			};
			static_assert(sizeof(Descriptor) == 64);
			const Descriptor instance{{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, 0, 255, 0, 0};
			geometry->instances = Send<id>(context->device, "newBufferWithBytes:length:options:", &instance, sizeof(instance), std::size_t(0));
			geometry->structures = Send<id>(Send<id>(reinterpret_cast<id>(objc_getClass("NSArray")), "arrayWithObject:", geometry->structure), "retain");
			valid = geometry->instances && geometry->structures;
			if (valid) {
				id descriptor = Send<id>(reinterpret_cast<id>(objc_getClass("MTLInstanceAccelerationStructureDescriptor")), "descriptor");
				Send(descriptor, "setInstancedAccelerationStructures:", geometry->structures);
				Send(descriptor, "setInstanceDescriptorBuffer:", geometry->instances);
				Send(descriptor, "setInstanceDescriptorStride:", sizeof(Descriptor));
				Send(descriptor, "setInstanceCount:", std::size_t(1));
				valid = BuildStructure(context, descriptor, geometry->scene);
			}
		}
		Send(pool, "drain");
		if (valid) return geometry;
		delete geometry;
		return nullptr;
	}

	void DestroyGeometry(Geometry* geometry) {
		delete geometry;
	}

	struct SurfaceSample {
		float position[4];
		float normal[4];
	};

	struct TriangleSurface {
		float normal[4];
		float diffuse[4];
		float parameters[4];
		float emission[4];
	};

	struct TraceLight {
		float positionRange[4];
		float directionType[4];
		float colorIntensity[4];
		float shape[4];
		std::uint32_t flags[4]{};
	};

	struct LightingResult {
		float radiance[4];
		float mask[4];
		float indirect[4];
	};

	inline const char* lightingShaderSource = R"(
	#include <metal_stdlib>
	#include <metal_raytracing>
	using namespace metal;
	using namespace raytracing;
	struct Surface { float4 position; float4 normal; };
	struct Triangle { float4 normal; float4 diffuse; float4 parameters; float4 emission; };
	struct Light { float4 positionRange; float4 directionType; float4 colorIntensity; float4 shape; uint4 flags; };
	struct Result { float4 radiance; float4 mask; float4 indirect; };
	struct Parameters { uint lightCount; uint samples; uint seed; uint triangleCount; };
	float Random(thread uint& state) {
		state = state * 747796405u + 2891336453u;
		uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
		return float((word >> 22u) ^ word) * (1.0 / 4294967296.0);
	}
	float3 Hemisphere(float3 n, thread uint& state) {
		float a = 6.28318530718 * Random(state);
		float r = sqrt(Random(state));
		float3 tangent = normalize(cross(abs(n.z) < 0.999 ? float3(0,0,1) : float3(0,1,0), n));
		return tangent * (r * cos(a)) + cross(n,tangent) * (r * sin(a)) + n * sqrt(max(0.0,1.0-r*r));
	}
	float3 Direct(float3 position, float3 normal, device const Light* lights, uint lightCount, instance_acceleration_structure geometry, thread uint& state, thread float4& mask, bool primary, float2 stratum) {
		float3 result = 0.0;
		float epsilon = max(0.000001, max(abs(position.x), max(abs(position.y), abs(position.z))) * 0.00000024);
		for (uint index = 0; index < lightCount; ++index) {
			Light light = lights[index];
			float3 toLight = light.positionRange.xyz - position;
			float distance = length(toLight);
			bool directional = light.directionType.w < 0.5;
			float3 direction = directional ? -light.directionType.xyz : toLight / max(distance, 1e-6);
			float attenuation = 1.0;
			if (!directional) {
				if (distance >= light.positionRange.w) continue;
				float ratio = distance / light.positionRange.w;
				float fade = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
				attenuation = fade * fade / max(distance * distance, max(light.shape.x * light.shape.x, 0.0001));
				if (light.directionType.w > 1.5) {
					float cosine = dot(light.directionType.xyz, -direction);
					attenuation *= light.shape.y > light.shape.z ? smoothstep(light.shape.z, light.shape.y, cosine) : step(light.shape.z, cosine);
				}
			}
			float cosine = dot(normal, direction);
			if (cosine <= 0.0 || attenuation <= 0.0) continue;
			if (light.shape.w > 0.5) {
				float3 axis = normalize(cross(abs(direction.z) < 0.999 ? float3(0,0,1) : float3(0,1,0), direction));
				float angle = 6.28318530718 * (primary ? stratum.x : Random(state));
				float radius = sqrt(primary ? stratum.y : Random(state)) * (directional ? 0.00471238898 : max(light.shape.x, 0.0));
				float3 disk = axis * (radius * cos(angle)) + cross(direction, axis) * (radius * sin(angle));
				ray shadow;
				shadow.origin = position + normal * epsilon;
				shadow.direction = directional ? normalize(direction + disk) : normalize(toLight + disk);
				shadow.min_distance = 0.0;
				shadow.max_distance = directional ? 1e20 : max(length(toLight + disk) - epsilon, epsilon);
				intersector<triangle_data, instancing> visibility;
				visibility.accept_any_intersection(true);
				if (visibility.intersect(shadow, geometry).type != intersection_type::none) continue;
			}
			if (primary && light.flags.z < 4u) mask[light.flags.z] += 1.0;
			result += light.colorIntensity.rgb * (light.colorIntensity.w * attenuation * cosine * 0.31830988618);
		}
		return result;
	}
	kernel void traceLighting(device const Surface* surfaces [[buffer(0)]], device Result* output [[buffer(1)]], instance_acceleration_structure geometry [[buffer(2)]], device const Triangle* triangles [[buffer(3)]], device const Light* lights [[buffer(4)]], constant Parameters& parameters [[buffer(5)]], uint index [[thread_position_in_grid]]) {
		uint state = (index + 1u) * 9781u ^ parameters.seed;
		float3 accumulated = 0.0;
		float3 direct = 0.0;
		float4 mask = 0.0;
		float2 rotation = float2(Random(state), Random(state));
		float3 startPosition = surfaces[index].position.xyz;
		float3 startNormal = normalize(surfaces[index].normal.xyz);
		bool capture = surfaces[index].position.w > 0.5;
		bool indirect = surfaces[index].normal.w > 0.5;
		uint capturePrimitive = 0u;
		if (capture) {
			ray view;
			view.origin = startPosition;
			view.direction = startNormal;
			view.min_distance = 0.0;
			view.max_distance = 1e20;
			intersector<triangle_data, instancing> viewTracer;
			auto viewHit = viewTracer.intersect(view, geometry);
			if (viewHit.type == intersection_type::none || viewHit.primitive_id >= parameters.triangleCount) {
				output[index].radiance = float4(0.0);
				output[index].mask = float4(0.0);
				output[index].indirect = float4(0.0);
				return;
			}
			capturePrimitive = viewHit.primitive_id;
			startPosition = view.origin + view.direction * viewHit.distance;
			float3 surfaceNormal = normalize(triangles[capturePrimitive].normal.xyz);
			startNormal = dot(surfaceNormal, view.direction) > 0.0 ? -surfaceNormal : surfaceNormal;
		}
		for (uint sample = 0; sample < parameters.samples; ++sample) {
			float3 position = startPosition;
			float3 normal = startNormal;
			float3 throughput = 1.0;
			float2 stratum = fract(rotation + float(sample) * float2(0.7548776662, 0.5698402910));
			for (uint bounce = 0; bounce < 4; ++bounce) {
				if (bounce) accumulated += throughput * Direct(position, normal, lights, parameters.lightCount, geometry, state, mask, false, stratum);
				else if (!indirect) direct += Direct(position, normal, lights, parameters.lightCount, geometry, state, mask, true, stratum);
				if (bounce == 3) break;
				float epsilon = max(0.000001, max(abs(position.x), max(abs(position.y), abs(position.z))) * 0.00000024);
				ray path;
				path.origin = position + normal * epsilon;
				path.direction = Hemisphere(normal, state);
				path.min_distance = 0.0;
				path.max_distance = 1e20;
				intersector<triangle_data, instancing> tracer;
				auto hit = tracer.intersect(path, geometry);
				if (hit.type == intersection_type::none || hit.primitive_id >= parameters.triangleCount) break;
				Triangle triangle = triangles[hit.primitive_id];
				position = path.origin + path.direction * hit.distance;
				normal = normalize(triangle.normal.xyz);
				if (dot(normal, path.direction) > 0.0) normal = -normal;
				if (dot(triangle.normal.xyz, path.direction) < 0.0) accumulated += throughput * triangle.emission.rgb;
				float metallic = clamp(triangle.parameters.y, 0.0, 1.0);
				float3 f0 = mix(float3(0.04), triangle.diffuse.rgb, metallic);
				throughput *= (1.0 - f0) * (1.0 - metallic) * triangle.diffuse.rgb;
				if (max(throughput.x, max(throughput.y, throughput.z)) <= 0.0) break;
			}
		}
		output[index].radiance = float4((direct + accumulated) / float(parameters.samples), 1.0);
		output[index].indirect = float4(accumulated / float(parameters.samples), 0.0);
		output[index].mask = capture ? float4(as_type<float>(capturePrimitive), 1.0, 0.0, 0.0) : mask / float(parameters.samples);
	}
	)";

	bool TraceLighting(Context* context, Geometry* geometry, const SurfaceSample* surfaces, std::size_t count, const TriangleSurface* triangles, std::size_t triangleCount, const TraceLight* lights, std::size_t lightCount, std::uint32_t samples, std::uint32_t seed, LightingResult* output) {
		if (!context || !geometry || !surfaces || !output || !count || !triangles || !triangleCount || !samples || (lightCount && !lights)) return false;
		if (count > UINT32_MAX || triangleCount > UINT32_MAX || lightCount > UINT32_MAX || count > std::numeric_limits<std::size_t>::max() / sizeof(LightingResult) || triangleCount > std::numeric_limits<std::size_t>::max() / sizeof(TriangleSurface) || lightCount > std::numeric_limits<std::size_t>::max() / sizeof(TraceLight)) return false;
		id pool = Send<id>(reinterpret_cast<id>(objc_getClass("NSAutoreleasePool")), "new");
		if (!context->lightingPipeline) {
			id text = Send<id>(reinterpret_cast<id>(objc_getClass("NSString")), "stringWithUTF8String:", lightingShaderSource);
			id error = nullptr;
			id library = Send<id>(context->device, "newLibraryWithSource:options:error:", text, id(nullptr), &error);
			id name = Send<id>(reinterpret_cast<id>(objc_getClass("NSString")), "stringWithUTF8String:", "traceLighting");
			id function = Send<id>(library, "newFunctionWithName:", name);
			if (function) context->lightingPipeline = Send<id>(context->device, "newComputePipelineStateWithFunction:error:", function, &error);
			Send(function, "release");
			Send(library, "release");
		}
		TraceLight empty{};
		if (!geometry->triangles) geometry->triangles = Send<id>(context->device, "newBufferWithBytes:length:options:", triangles, triangleCount * sizeof(TriangleSurface), std::size_t(0));
		if (!geometry->lights) geometry->lights = Send<id>(context->device, "newBufferWithBytes:length:options:", lightCount ? lights : &empty, (lightCount ? lightCount : 1) * sizeof(TraceLight), std::size_t(0));
		id buffers[2] = {
			Send<id>(context->device, "newBufferWithBytes:length:options:", surfaces, count * sizeof(SurfaceSample), std::size_t(0)),
			Send<id>(context->device, "newBufferWithLength:options:", count * sizeof(LightingResult), std::size_t(0))
		};
		id command = Send<id>(context->queue, "commandBuffer");
		id encoder = Send<id>(command, "computeCommandEncoder");
		bool valid = context->lightingPipeline && encoder && buffers[0] && buffers[1] && geometry->triangles && geometry->lights;
		if (valid) {
			Send(encoder, "setComputePipelineState:", context->lightingPipeline);
			Send(encoder, "setBuffer:offset:atIndex:", buffers[0], std::size_t(0), std::size_t(0));
			Send(encoder, "setBuffer:offset:atIndex:", buffers[1], std::size_t(0), std::size_t(1));
			Send(encoder, "setAccelerationStructure:atBufferIndex:", geometry->scene, std::size_t(2));
			Send(encoder, "useResource:usage:", geometry->structure, std::size_t(1));
			Send(encoder, "setBuffer:offset:atIndex:", geometry->triangles, std::size_t(0), std::size_t(3));
			Send(encoder, "setBuffer:offset:atIndex:", geometry->lights, std::size_t(0), std::size_t(4));
			const std::uint32_t parameters[] = {static_cast<std::uint32_t>(lightCount), samples, seed, static_cast<std::uint32_t>(triangleCount)};
			Send(encoder, "setBytes:length:atIndex:", static_cast<const void*>(parameters), sizeof(parameters), std::size_t(5));
			struct Size { std::size_t width, height, depth; };
			const auto maximum = Send<std::size_t>(context->lightingPipeline, "maxTotalThreadsPerThreadgroup");
			Send(encoder, "dispatchThreads:threadsPerThreadgroup:", Size{count, 1, 1}, Size{maximum < 64 ? maximum : 64, 1, 1});
		}
		Send(encoder, "endEncoding");
		if (valid) {
			Send(command, "commit");
			Send(command, "waitUntilCompleted");
			valid = Send<std::size_t>(command, "status") == 4;
			if (valid) {
				const void* data = Send<void*>(buffers[1], "contents");
				valid = data != nullptr;
				if (valid) std::memcpy(output, data, count * sizeof(LightingResult));
			}
		}
		for (id buffer : buffers) Send(buffer, "release");
		Send(pool, "drain");
		return valid;
	}
}

namespace Sapphire::Graphics {
	struct GPUBackend { const char* driver; SDL_GPUShaderFormat shaderFormat; };
	inline constexpr GPUBackend gpuBackend{"metal", SDL_GPU_SHADERFORMAT_MSL};
	struct ShaderCode { const Uint8* bytes = nullptr; std::size_t size = 0; };
	static ShaderCode PrepareShaderCode(const char* source, const wchar_t*) {
		return {reinterpret_cast<const Uint8*>(source), std::strlen(source) + 1};
	}
}


namespace Sapphire::Graphics::Shaders {
	inline const std::string materialBlendPreamble = R"(#include <metal_stdlib>
	using namespace metal;

	#define ALIGNED_BLEND 1
	#undef MaterialTexture
	#undef SAMPLE_SURFACE
	#define MaterialTexture texture2d_array<float>
	#define MaterialSampler sampler
	#define MATERIAL_MIX mix
	#define SAMPLE_SURFACE(map, s, uv, n, dx, dy, isNormal) SampleMaterial(map, s, uv, n, dx, dy, isNormal)
	#ifdef MATERIAL_VERTEX
	#define MATERIAL_SAMPLE(map, s, uv, layer, dx, dy) map.sample(s, uv, uint(layer), level(0.0))
	#else
	#define MATERIAL_SAMPLE(map, s, uv, layer, dx, dy) map.sample(s, uv, uint(layer), gradient2d(dx, dy))
	#endif
	float3 MaterialWorldNormal(float3 n, float4x4 model) {
		float3 x = model[0].xyz;
		float3 y = model[1].xyz;
		float3 z = model[2].xyz;
		float3 value = cross(y,z) * n.x + cross(z,x) * n.y + cross(x,y) * n.z;
		value *= dot(x,cross(y,z)) < 0.0 ? -1.0 : 1.0;
		return value * rsqrt(max(dot(value,value),1e-20));
	}
	)";
	inline const std::string materialShaderDefaults = R"(
	#ifndef MaterialTexture
	#define MaterialTexture texture2d<float>
	#endif
	#ifndef SAMPLE_SURFACE
	#ifdef MATERIAL_VERTEX
	#define SAMPLE_SURFACE(map, s, uv, n, dx, dy, isNormal) map.sample(s, uv, level(0.0))
	#else
	#define SAMPLE_SURFACE(map, s, uv, n, dx, dy, isNormal) map.sample(s, uv, gradient2d(dx, dy))
	#endif
	#endif
	)";

	inline const std::string particleVertexModifierSource = "void ModifyVertex(thread float3& position, thread float3& normal, thread float4& color, float4 instanceData, float time, float4x4 model) { color *= instanceData; }";

	inline const std::string deformationShaderSource = R"(
	#include <metal_stdlib>
	using namespace metal;
	struct InstanceAxes { float3 x; float3 y; float3 z; };
	InstanceAxes PrepareInstanceAxes(float4 q) {
		float3 d = q.xyz * 2.0;
		float xx = q.x * d.x, yy = q.y * d.y, zz = q.z * d.z, xy = q.x * d.y, xz = q.x * d.z, yz = q.y * d.z, wx = q.w * d.x, wy = q.w * d.y, wz = q.w * d.z;
		InstanceAxes axes = {float3(1.0 - yy - zz, xy + wz, xz - wy), float3(xy - wz, 1.0 - xx - zz, yz + wx), float3(xz + wy, yz - wx, 1.0 - xx - yy)};
		return axes;
	}
	float3 InstanceRotate(float3 point, InstanceAxes axes) { return axes.x * point.x + axes.y * point.y + axes.z * point.z; }
	float3 InstanceNormal(float3 normal, float3 scale, InstanceAxes axes) {
		float3 inverseScale = select(float3(0.0), 1.0 / scale, abs(scale) > float3(0.0001));
		float3 result = InstanceRotate(normal * inverseScale, axes);
		float lengthSquared = dot(result, result);
		return lengthSquared > 0.0 ? result * rsqrt(lengthSquared) : float3(0.0);
	}

	float3 Deform(float3 position, float3 normal, float2 uv, float4 color, float4x4 model, float4 parameters, MaterialTexture heightMap, sampler heightSampler, MaterialTexture maskMap, sampler maskSampler) {
		if (parameters.x != 0.0) position += normal * ((SAMPLE_SURFACE(heightMap, heightSampler, uv, MaterialWorldNormal(normal, model), float2(0.0), float2(0.0), false).r - 0.5) * SAMPLE_SURFACE(maskMap, maskSampler, uv, MaterialWorldNormal(normal, model), float2(0.0), float2(0.0), false).r * parameters.x);
		return position;
	}
	#ifndef CUSTOM_MODIFIER
	void ModifyVertex(thread float3& position, thread float3& normal, thread float4& color, float4 instanceData, float time, float4x4 model) {}
	#endif
	)";

	inline const std::string meshVertexPreparationSource = R"(
	struct VertexInput { float3 position [[attribute(0)]]; float3 normal [[attribute(1)]]; float2 uv [[attribute(2)]]; float4 color [[attribute(3)]]; float2 lightingUV [[attribute(8)]];
		#if SKINNED
		ushort4 boneIndices [[attribute(4)]]; float4 boneWeights [[attribute(5)]];
		#endif
		#if INSTANCED
		float3 instancePosition [[attribute(4)]]; float4 instanceRotation [[attribute(5)]]; float3 instanceScale [[attribute(6)]]; float4 instanceData [[attribute(7)]];
		#endif
	};
	void PrepareVertex(VertexInput input, float4 uvTransform, float4 displacementParameters, float4x4 model,
	#if SKINNED
	device const float4x4* boneMatrices,
	#endif
	MaterialTexture heightMap, sampler heightSampler, MaterialTexture maskMap, sampler maskSampler,
	thread float3& position, thread float3& normal, thread float2& uv, thread float4& color, thread float4& instanceData) {
		uv = input.uv * uvTransform.xy + uvTransform.zw;
		float3 localPosition = input.position;
		normal = input.normal;
		color = input.color;
		#if SKINNED
		float4 skinnedPosition = float4(0.0);
		float3 skinnedNormal = float3(0.0);
		for (uint influence = 0; influence < 4; ++influence) {
			float weight = input.boneWeights[influence];
			skinnedPosition += (boneMatrices[input.boneIndices[influence]] * float4(localPosition, 1.0)) * weight;
			skinnedNormal += (boneMatrices[input.boneIndices[influence]] * float4(normal, 0.0)).xyz * weight;
		}
		localPosition = skinnedPosition.xyz;
		normal = normalize(skinnedNormal);
		#endif
		#if INSTANCED
		InstanceAxes instanceAxes = PrepareInstanceAxes(input.instanceRotation);
		localPosition = input.instancePosition + InstanceRotate(localPosition * input.instanceScale, instanceAxes);
		normal = InstanceNormal(normal, input.instanceScale, instanceAxes);
		instanceData = input.instanceData;
		#else
		instanceData = float4(0.0);
		#endif
		position = Deform(localPosition, normal, uv, color, model, displacementParameters, heightMap, heightSampler, maskMap, maskSampler);
	}
	)";

	inline const std::string vertexShaderSource = deformationShaderSource + meshVertexPreparationSource + R"(
	struct VertexOutput { float4 position [[position]]; float2 uv; float4 color; float3 worldPosition; float3 worldNormal; float2 lightingUV;
		#if CUSTOM_FRAGMENT_NORMAL
		float3 baseWorldPosition;
		#endif
		#ifdef SAMPLED_MODIFIER
		float4 modifierData;
		#endif
	};
	struct ObjectUniforms { float4x4 mvp; float4x4 model; float4x4 normal; float4 displacementParameters; float4 uvTransform; float4 modifierTime; };
	vertex VertexOutput main0(VertexInput input [[stage_in]], constant ObjectUniforms& uniforms [[buffer(0)]],
	#if SKINNED
	device const float4x4* boneMatrices [[buffer(1)]],
	#endif
	MaterialTexture heightMap [[texture(0)]], sampler heightSampler [[sampler(0)]], MaterialTexture maskMap [[texture(1)]], sampler maskSampler [[sampler(1)]]) {
		VertexOutput output;
		float2 uv;
		float3 localNormal;
		float4 color;
		float3 position;
		float4 instanceData;
		PrepareVertex(input, uniforms.uvTransform, uniforms.displacementParameters, uniforms.model,
		#if SKINNED
		boneMatrices,
		#endif
		heightMap, heightSampler, maskMap, maskSampler, position, localNormal, uv, color, instanceData);
		#if CUSTOM_FRAGMENT_NORMAL
		output.baseWorldPosition = (uniforms.model * float4(position, 1.0)).xyz;
		#endif
		#ifdef SAMPLED_MODIFIER
		ModifySampledVertex(position, uniforms.modifierTime.x, uniforms.model, heightMap, output.modifierData);
		#else
		ModifyVertex(position, localNormal, color, instanceData, uniforms.modifierTime.x, uniforms.model);
		#endif
		output.position = uniforms.mvp * float4(position, 1.0);
		output.uv = uv;
		output.lightingUV = input.lightingUV;
		output.color = color;
		output.worldPosition = (uniforms.model * float4(position, 1.0)).xyz;
		output.worldNormal = normalize((uniforms.normal * float4(localNormal, 0.0)).xyz);
		return output;
	}
	)";

	inline const std::string fogCommonShaderSource = R"(
	#include <metal_stdlib>
	using namespace metal;
	struct FrameUniforms {
		float4 cameraPosition; float4 modifierTime; float4 fogColor; float4 fogParameters; float4 fogHeightParameters;
		float4 fogVolumeParameters; float4 fogSliceParameters; float4 fogScreenParameters; float4 fogViewParameters;
		float4 cameraRight; float4 cameraUp; float4 cameraForward;
		float4 ambientLightDown;
		float4 ambientLightUp;
		float4 toneParameters;
		float4 lightInfo;
		uint4 lightTiles;
	};
	float HeightFogProfileRay(float verticalDirection, float rayLength, constant FrameUniforms& frame, float4 profile) {
		float endDistance = min(rayLength, profile.w);
		float startHeight = frame.cameraPosition.z;
		float endHeight = frame.cameraPosition.z + verticalDirection * endDistance;
		float falloff = profile.y;
		float density = profile.x * exp2(clamp(-falloff * (min(startHeight, endHeight) - profile.z), -80.0, 80.0));
		float heightChange = falloff * abs(endHeight - startHeight) * 0.69314718056;
		float integral = heightChange < 0.01 ? 1.0 - heightChange * 0.5 + heightChange * heightChange / 6.0 : (1.0 - exp2(-heightChange * 1.44269504089)) / heightChange;
		float distance = min(rayLength / profile.w, 1.0);
		float distanceSquared = distance * distance;
		float distanceFourth = distanceSquared * distanceSquared;
		float opticalDepth = min(density * endDistance * integral + 4.6 * distanceFourth * distanceFourth, 80.0);
		return 1.0 - exp2(-opticalDepth * 1.44269504089);
	}
	float HeightFogProfile(float3 position, constant FrameUniforms& frame, float4 profile) {
		float3 ray = position - frame.cameraPosition.xyz;
		float rayLength = length(ray);
		return HeightFogProfileRay(ray.z / max(rayLength, 0.000001), rayLength, frame, profile);
	}

	float HeightFog(float3 position, constant FrameUniforms& frame) {
		if (frame.fogParameters.z < 0.5) return 0.0;
		return HeightFogProfile(position, frame, float4(frame.fogHeightParameters.x, frame.fogHeightParameters.y, frame.fogHeightParameters.z, frame.fogParameters.y));
	}
	float3 AmbientLight(float3 direction, constant FrameUniforms& frame) {
		return mix(frame.ambientLightUp.rgb, frame.ambientLightDown.rgb, saturate(direction.z * 0.5 + 0.5)) * frame.ambientLightDown.a;
	}
	float3 DecodeColor(float3 color, constant FrameUniforms& frame) {
		if (frame.fogHeightParameters.w < 0.5) color = select(pow((color + 0.055) / 1.055, float3(2.4)), color / 12.92, color <= 0.04045);
		if (frame.toneParameters.y > 0.5) {
			color = min(color, float3(0.999));
			float3 a = color * 2.43 - 2.51;
			float3 b = color * 0.59 - 0.03;
			color = (-b - sqrt(max(b * b - 4.0 * a * color * 0.14, float3(0.0)))) / (2.0 * a);
		}
		return color / max(frame.toneParameters.x, 0.0001);
	}
	float3 EncodeColor(float3 color, constant FrameUniforms& frame, float2 pixelPosition) {
		color = max(color, float3(0.0)) * frame.toneParameters.x;
		if (frame.toneParameters.y > 0.5) color = saturate(color * (2.51 * color + 0.03) / (color * (2.43 * color + 0.59) + 0.14));
		if (frame.fogHeightParameters.w < 0.5) color = select(1.055 * pow(color, float3(1.0 / 2.4)) - 0.055, color * 12.92, color <= 0.0031308);
		uint2 pixel = uint2(pixelPosition);
		uint noiseBits = pixel.x * 0x8da6b343u ^ pixel.y * 0xd8163841u;
		noiseBits ^= noiseBits >> 16;
		noiseBits *= 0x7feb352du;
		noiseBits ^= noiseBits >> 15;
		float dither = (float(noiseBits & 0x00ffffffu) / 16777216.0 - 0.5) / 510.0;
		return max(color + dither, float3(0.0));
	}
	)";

	inline const std::string fogComputeShaderSource = fogCommonShaderSource + R"(
	struct FogDensityInputUniforms { float4 boundsMinimum; float4 boundsMaximum; float4 parameters; float4 grid; };
	struct FogComputeUniforms { FrameUniforms frame; uint4 densityInputCount; FogDensityInputUniforms densityInputs[5]; float4 sliceDistances[64]; };
	kernel void main0(uint2 gid [[thread_position_in_grid]], constant FogComputeUniforms& uniforms [[buffer(0)]], texture3d<float> densityMap0 [[texture(0)]], sampler densitySampler0 [[sampler(0)]], texture3d<float> densityMap1 [[texture(1)]], sampler densitySampler1 [[sampler(1)]], texture3d<float> densityMap2 [[texture(2)]], sampler densitySampler2 [[sampler(2)]], texture3d<float> densityMap3 [[texture(3)]], sampler densitySampler3 [[sampler(3)]], texture3d<float, access::write> fogOutput [[texture(4)]]) {
		constant FrameUniforms& frame = uniforms.frame;
		uint2 gridSize = uint2(frame.fogVolumeParameters.zw);
		if (gid.x >= gridSize.x || gid.y >= gridSize.y) return;
		float2 uv = (float2(gid) + 0.5) / float2(gridSize);
		float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
		float3 ray = normalize(frame.cameraForward.xyz + frame.cameraRight.xyz * ndc.x * frame.fogViewParameters.x * frame.fogViewParameters.y + frame.cameraUp.xyz * ndc.y * frame.fogViewParameters.x);
		float nearClip = frame.fogViewParameters.z;
		float farClip = frame.fogViewParameters.w;
		uint sliceCount = max(uint(frame.fogSliceParameters.x), 1u);
		float previousDistance = nearClip;
		float previousFog[5] = {0.0};
		float transmittance = 1.0;
		float3 scattering = float3(0.0);
		float3 baseLighting = (frame.ambientLightDown.rgb + frame.ambientLightUp.rgb) * (0.5 * frame.ambientLightDown.a);
		for (uint slice = 0; slice < sliceCount; ++slice) {
			float distance = uniforms.sliceDistances[slice / 4][slice % 4];
			float3 position = frame.cameraPosition.xyz + ray * distance;
			float segmentTransmittance = 1.0;
			for (uint sourceIndex = 0; sourceIndex <= uniforms.densityInputCount.x; ++sourceIndex) {
				if (sourceIndex == 0 && frame.fogParameters.z < 0.5) continue;
				FogDensityInputUniforms source = uniforms.densityInputs[sourceIndex];
				if (source.parameters.x < 0.5) {
					float fog = HeightFogProfileRay(ray.z, distance, frame, float4(source.parameters.y, source.parameters.z, source.parameters.w, source.grid.w));
					float previousTransmittance = 1.0 - previousFog[sourceIndex];
					segmentTransmittance *= clamp((1.0 - fog) / max(previousTransmittance, 0.000001), 0.0, 1.0);
					previousFog[sourceIndex] = fog;
				}
				else {
					float3 extent = source.boundsMaximum.xyz - source.boundsMinimum.xyz;
					float3 coordinate = (position - source.boundsMinimum.xyz) / max(extent, float3(0.000001));
					if (all(coordinate >= float3(0.0)) && all(coordinate <= float3(1.0))) {
						float density = 0.0;
						if (sourceIndex == 1) density = densityMap0.sample(densitySampler0, coordinate).r;
						else if (sourceIndex == 2) density = densityMap1.sample(densitySampler1, coordinate).r;
						else if (sourceIndex == 3) density = densityMap2.sample(densitySampler2, coordinate).r;
						else if (sourceIndex == 4) density = densityMap3.sample(densitySampler3, coordinate).r;
						segmentTransmittance *= exp(-max(density, 0.0) * max(distance - previousDistance, 0.0));
					}
				}
			}
			segmentTransmittance = clamp(segmentTransmittance, 0.0, 1.0);
			float segmentScattering = transmittance * (1.0 - segmentTransmittance) * frame.fogVolumeParameters.y;
			float3 lighting = baseLighting;
			scattering += frame.fogColor.rgb * lighting * segmentScattering;
			transmittance *= segmentTransmittance;
			previousDistance = distance;
			fogOutput.write(float4(scattering, transmittance), uint3(gid, slice));
		}
	}
	)";

	inline const std::string fogBackgroundVertexShaderSource = R"(
	#include <metal_stdlib>
	using namespace metal;
	struct VertexOutput { float4 position [[position]]; };
	vertex VertexOutput main0(uint vertexId [[vertex_id]]) {
		float2 positions[3] = {float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0)};
		VertexOutput output;
		output.position = float4(positions[vertexId], 1.0, 1.0);
		return output;
	}
	)";

	inline const std::string fogBackgroundFragmentShaderSource = fogCommonShaderSource + R"(
	struct BackgroundUniforms { float4 color; };
	fragment float4 main0(float4 position [[position]], constant BackgroundUniforms& background [[buffer(0)]], constant FrameUniforms& frame [[buffer(1)]], texture3d<float> fogVolumeMap [[texture(0)]], sampler fogVolumeSampler [[sampler(0)]]) {
		float2 screenUV = position.xy / frame.fogScreenParameters.xy;
		float sliceCount = max(frame.fogSliceParameters.x, 1.0);
		float3 fogCoordinate = float3(screenUV, (sliceCount - 0.5) / sliceCount);
		float4 integratedFog = fogVolumeMap.sample(fogVolumeSampler, fogCoordinate);
		float3 color = background.color.rgb * integratedFog.a + integratedFog.rgb;
		color = EncodeColor(color, frame, position.xy);
		return float4(color, 1.0);
	}
	)";

	inline const std::string fragmentShaderSource = fogCommonShaderSource + R"(
	struct FragmentInput { float4 position [[position]]; float2 uv; float4 color; float3 worldPosition; float3 worldNormal; float2 lightingUV;
		#if CUSTOM_FRAGMENT_NORMAL
		float3 baseWorldPosition;
		#endif
		#ifdef SAMPLED_MODIFIER
		float4 modifierData;
		#endif
	};
	struct FragmentUniforms { float4 lightingParameters; float4 baseColor; float4 surfaceParameters; float4 customData[4]; float4 probePosition; float4 probeExtent; float4 emissive; float4 probeParameters; float4 probeIrradiance[4]; };
	float3 ReflectionLight(texturecube_array<float> map, sampler mapSampler, constant FragmentUniforms& uniforms, constant FrameUniforms& frame, float3 position, float3 direction, float roughness, float scale) {
		float3 light = AmbientLight(direction, frame);
		if (uniforms.probePosition.w < 0.0) return light;
		float3 offset = position - uniforms.probePosition.xyz;
		float3 lookup = direction;
		if (all(abs(offset) < uniforms.probeExtent.xyz)) {
			float3 safe = select(direction, float3(1e-6), abs(direction) < 1e-6);
			float3 boundary = select(-uniforms.probeExtent.xyz, uniforms.probeExtent.xyz, safe > 0.0);
			float3 distances = (boundary - offset) / safe;
			lookup = offset + direction * min(distances.x, min(distances.y, distances.z));
		}
		return light + map.sample(mapSampler, lookup, uint(uniforms.probePosition.w), level(roughness * uniforms.probeExtent.w)).rgb * scale;
	}
	#ifndef CUSTOM_FRAGMENT_NORMAL
	void ModifyFragmentNormal(thread float3& normal, float3 baseWorldPosition, float3 worldPosition, float2 uv, float time) {}
	#endif
	#if CUSTOM_DEPTH_SURFACE
	float ViewDepth(depth2d<float> map, float2 uv, constant FrameUniforms& frame) {
		constexpr sampler depthSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
		float depth = map.sample(depthSampler, uv, level(0.0));
		return frame.fogViewParameters.z * frame.fogViewParameters.w / (frame.fogViewParameters.w - depth * (frame.fogViewParameters.w - frame.fogViewParameters.z));
	}
	#endif
	fragment float4 main0(FragmentInput input [[stage_in]], constant FragmentUniforms& uniforms [[buffer(0)]], constant FrameUniforms& frame [[buffer(1)]], MaterialTexture image [[texture(0)]], sampler imageSampler [[sampler(0)]], MaterialTexture normalMap [[texture(1)]], sampler normalSampler [[sampler(1)]], MaterialTexture ormMap [[texture(2)]], sampler ormSampler [[sampler(2)]], texture3d<float> fogVolumeMap [[texture(3)]], sampler fogVolumeSampler [[sampler(3)]]
	, texture2d<float> lightingMap [[texture(4)]], sampler lightingSampler [[sampler(4)]]
	, texture2d<float> shadowMaskMap [[texture(5)]], sampler shadowMaskSampler [[sampler(5)]]
	, depth2d_array<float> cascadeShadowMap [[texture(6)]], sampler shadowSampler [[sampler(6)]]
	, depth2d_array<float> localShadowMap [[texture(7)]], sampler localShadowSampler [[sampler(7)]]
	, texturecube_array<float> reflectionMap [[texture(8)]], sampler reflectionSampler [[sampler(8)]]
	, device const SceneLight* sceneLights [[buffer(2)]]
	, device const uint* lightTiles [[buffer(3)]]
	, device const ShadowView* shadowViews [[buffer(4)]]
	, bool frontFacing [[front_facing]]
	#if CUSTOM_DEPTH_SURFACE
	, depth2d<float> sceneDepth [[texture(9)]]
	, texture2d<float> sceneColor [[texture(10)]]
	#endif
	) {
		uint materialFlags = uint(uniforms.lightingParameters.x);
		if (!frontFacing) materialFlags &= ~128u;
		bool twoSided = (materialFlags & 32u) != 0u;
		float2 duvdx = dfdx(input.uv);
		float2 duvdy = dfdy(input.uv);
		float3 normal = (materialFlags & 16u) != 0u ? float3(0.0) : normalize(input.worldNormal);
		if ((materialFlags & 16u) == 0u && (materialFlags & 1u) != 0u) {
			float3 dpdx = dfdx(input.worldPosition);
			float3 dpdy = dfdy(input.worldPosition);
			float determinant = duvdx.x * duvdy.y - duvdx.y * duvdy.x;
			if (determinant * determinant > 1e-8 * dot(duvdx, duvdx) * dot(duvdy, duvdy)) {
				float3 tangent = (dpdx * duvdy.y - dpdy * duvdx.y) / determinant;
				float3 uvBitangent = (dpdy * duvdx.x - dpdx * duvdy.x) / determinant;
				tangent -= normal * dot(normal, tangent);
				tangent *= rsqrt(max(dot(tangent, tangent), 1e-20));
				float3 bitangent = cross(normal, tangent);
				if (dot(bitangent, uvBitangent) < 0.0) bitangent = -bitangent;
				float3 mappedNormal = SAMPLE_SURFACE(normalMap, normalSampler, input.uv, normalize(input.worldNormal), duvdx, duvdy, true).xyz * 2.0 - 1.0;
				mappedNormal.xy *= float2(uniforms.surfaceParameters.y, uniforms.surfaceParameters.y * uniforms.surfaceParameters.w);
				normal = normalize(tangent * mappedNormal.x + bitangent * mappedNormal.y + normal * mappedNormal.z);
			}
		}
		#if CUSTOM_FRAGMENT_NORMAL
		if ((materialFlags & 16u) == 0u) ModifyFragmentNormal(normal, input.baseWorldPosition, input.worldPosition, input.uv, frame.modifierTime.x);
		normal = normalize(normal);
		#endif
		float4 texel = SAMPLE_SURFACE(image, imageSampler, input.uv, normalize(input.worldNormal), duvdx, duvdy, false);
		#if ALPHA_MASKED
		if (texel.a < 0.5) discard_fragment();
		#endif
		float fog = 0.0;
		float3 fogScattering = float3(0.0);
		float fogTransmittance = 1.0;
		if (frame.fogVolumeParameters.x > 0.5) {
			float nearClip = frame.fogViewParameters.z;
			float farClip = frame.fogViewParameters.w;
			float rayLength = length(input.worldPosition - frame.cameraPosition.xyz);
			float depth = clamp(log(max(rayLength, nearClip) / nearClip) / log(farClip / nearClip), 0.0, 1.0);
			float sliceCount = max(frame.fogSliceParameters.x, 1.0);
			float sliceCoordinate = depth * ((sliceCount - 1.0) / sliceCount) + (0.5 / sliceCount);
			float2 screenUV = input.position.xy / frame.fogScreenParameters.xy;
			float4 integratedFog = fogVolumeMap.sample(fogVolumeSampler, float3(screenUV, sliceCoordinate));
			fogScattering = integratedFog.rgb;
			fogTransmittance = integratedFog.a;
		}
		else {
			fog = HeightFog(input.worldPosition, frame);
			fogTransmittance = 1.0 - fog;
		}
		float opacity = input.color.a * texel.a * uniforms.lightingParameters.y;
		float coverage = (materialFlags & 256u) != 0u ? opacity : 1.0;
		if (fog >= 1.0 && frame.fogVolumeParameters.x < 0.5) return float4(EncodeColor(frame.fogColor.rgb, frame, input.position.xy) * coverage, opacity);
		if ((materialFlags & 16u) != 0u) {
			float3 tint = input.color.rgb * uniforms.baseColor.rgb * texel.rgb;
			float3 color = frame.fogVolumeParameters.x > 0.5 ? tint * fogTransmittance + fogScattering : mix(tint, frame.fogColor.rgb, fog);
			return float4(EncodeColor(color, frame, input.position.xy) * coverage, opacity);
		}
		float3 albedo = input.color.rgb * texel.rgb * uniforms.baseColor.rgb;
		float3 orm = (materialFlags & 2u) != 0u ? SAMPLE_SURFACE(ormMap, ormSampler, input.uv, normalize(input.worldNormal), duvdx, duvdy, false).rgb : float3(1.0);
		float metallic = clamp(uniforms.baseColor.a * orm.b, 0.0, 1.0);
		float roughness = clamp(uniforms.surfaceParameters.x * orm.g, 0.045, 1.0);
		float3 view = frame.cameraPosition.xyz - input.worldPosition;
		view *= rsqrt(max(dot(view, view), 0.000001));
		float3 surfaceRadiance = float3(0.0);
		#if CUSTOM_DEPTH_SURFACE
		float2 screenUV = input.position.xy / frame.fogScreenParameters.xy;
		float surfaceViewDepth = frame.fogViewParameters.z * frame.fogViewParameters.w / (frame.fogViewParameters.w - input.position.z * (frame.fogViewParameters.w - frame.fogViewParameters.z));
		float viewCosine = max(dot(-view, frame.cameraForward.xyz), 0.0001);
		float opaqueDistance = max(ViewDepth(sceneDepth, screenUV, frame) - surfaceViewDepth, 0.0) / viewCosine;
		float3 absorption = float3(0.0);
		ModifyDepthSurface(albedo, normal, roughness, surfaceRadiance, absorption, input.worldPosition, view, opaqueDistance, uniforms.customData, frame
		#ifdef SAMPLED_MODIFIER
		, normalMap, input.modifierData
		#endif
		);
		normal = normalize(normal);
		roughness = clamp(roughness, 0.045, 1.0);
		float3 bend = normal - normalize(input.worldNormal);
		float2 refracted = screenUV + float2(dot(bend, frame.cameraRight.xyz), -dot(bend, frame.cameraUp.xyz)) * (0.05 * saturate(opaqueDistance * 0.25));
		float refractedDistance = (ViewDepth(sceneDepth, refracted, frame) - surfaceViewDepth) / viewCosine;
		if (refractedDistance < 0.0) {
			refracted = screenUV;
			refractedDistance = opaqueDistance;
		}
		constexpr sampler colorSampler(coord::normalized, address::clamp_to_edge, filter::linear);
		float3 behind = sceneColor.sample(colorSampler, refracted, level(0.0)).rgb;
		behind = DecodeColor(behind, frame);
		float3 transmittance = exp(-absorption * refractedDistance);
		float grazing = 1.0 - saturate(dot(normal, view));
		float3 transmitted = behind * transmittance * (0.98 - 0.98 * grazing * grazing * grazing * grazing * grazing);
		albedo *= 1.0 - transmittance;
		#endif
		if (twoSided && !frontFacing) normal = -normal;
		float ao = mix(1.0, orm.r, uniforms.surfaceParameters.z);
		bool baked = (materialFlags & 128u) != 0u;
		float3 bakedLight = baked ? lightingMap.sample(lightingSampler, input.lightingUV, level(0.0)).rgb : float3(0.0);
		bool probed = !baked && uniforms.probePosition.w >= 0.0;
		float3 probeLight = probed ? max(uniforms.probeIrradiance[0].rgb + uniforms.probeIrradiance[1].rgb * normal.x + uniforms.probeIrradiance[2].rgb * normal.y + uniforms.probeIrradiance[3].rgb * normal.z, float3(0.0)) : float3(0.0);
		float reflectionScale = baked || probed ? saturate(dot(baked ? bakedLight : probeLight, float3(0.2126, 0.7152, 0.0722)) / max(uniforms.probeParameters.x, 1e-4)) : 1.0;
		#if CUSTOM_DEPTH_SURFACE
		float3 color = albedo * AmbientLight(normal, frame) * ao * 0.2 + surfaceRadiance;
		#else
		float3 ambientReflectance = mix(float3(0.04), albedo, metallic);
		float ambientGrazing = 1.0 - saturate(dot(normal, view));
		ambientReflectance += (max(float3(1.0 - roughness), ambientReflectance) - ambientReflectance) * (ambientGrazing * ambientGrazing * ambientGrazing * ambientGrazing * ambientGrazing);
		float3 color = (DiffuseColor(albedo, metallic) * (1.0 - ambientReflectance) * AmbientLight(normal, frame) + ambientReflectance * ReflectionLight(reflectionMap, reflectionSampler, uniforms, frame, input.worldPosition, reflect(-view, normal), roughness, reflectionScale)) * ao + surfaceRadiance;
		#endif
		float3 geometricNormal = cross(dfdx(input.worldPosition), dfdy(input.worldPosition));
		geometricNormal *= rsqrt(max(dot(geometricNormal, geometricNormal), 1e-20));
		if (dot(geometricNormal, normal) < 0.0) geometricNormal = -geometricNormal;
		float4 shadowMask = float4(1.0);
		if (baked) {
			color += DiffuseColor(albedo, metallic) * bakedLight * ao;
			shadowMask = shadowMaskMap.sample(lightingSampler, input.lightingUV, level(0.0));
		}
		else if (probed) color += DiffuseColor(albedo, metallic) * probeLight * ao;
		bool tiled = frame.lightTiles.z != 0u;
		uint tile = tiled ? min(uint(input.position.y) / frame.lightTiles.w, frame.lightTiles.y - 1u) * frame.lightTiles.x + min(uint(input.position.x) / frame.lightTiles.w, frame.lightTiles.x - 1u) : 0u;
		uint lightOffset = tiled ? lightTiles[tile * 2u] : 0u;
		uint lightCount = tiled ? lightTiles[tile * 2u + 1u] : uint(frame.lightInfo.x);
		color += DirectLighting(sceneLights, lightTiles, shadowViews, cascadeShadowMap, localShadowMap, shadowSampler, lightOffset, lightCount, tiled, input.worldPosition, normal, geometricNormal, view, albedo, roughness, metallic, baked, shadowMask, frame.cameraPosition.xyz, frame.cameraForward.xyz);

		float3 emitted = color + (frontFacing ? uniforms.emissive.rgb : float3(0.0));
		color = frame.fogVolumeParameters.x > 0.5 ? color * fogTransmittance + fogScattering : mix(color, frame.fogColor.rgb, fog);
		emitted = frame.fogVolumeParameters.x > 0.5 ? emitted * fogTransmittance + fogScattering : mix(emitted, frame.fogColor.rgb, fog);
		#if CUSTOM_DEPTH_SURFACE
		color += transmitted;
		emitted += transmitted;
		#endif
		float3 encoded = EncodeColor(color, frame, input.position.xy);
		return float4(encoded * coverage + (EncodeColor(emitted, frame, input.position.xy) - encoded), opacity);
	}
	)";

	inline constexpr const char* lightingShaderPrelude = R"(
	#define LIGHT_BUFFER(T) device const T*
	#define SHADOW_MAP depth2d_array<float>
	#define SHADOW_SAMPLER sampler
	#define SHADOW_TAP(map, shadowSampler, uv, layer, depth) map.sample_compare(shadowSampler, uv, layer, depth, level(0))
	#define LIGHT_MUL(matrix, value) ((matrix) * (value))
	)";

	inline constexpr const char* shadowFragmentShaderSource = R"(
	#include <metal_stdlib>
	using namespace metal;
	struct FragmentInput { float4 position [[position]]; float2 uv; float4 color; float3 worldNormal; };
	#if ALPHA_MASKED
	fragment void main0(FragmentInput input [[stage_in]], MaterialTexture image [[texture(0)]], sampler imageSampler [[sampler(0)]]) {
		if (SAMPLE_SURFACE(image, imageSampler, input.uv, normalize(input.worldNormal), float2(0.0,0.0), float2(0.0,0.0), false).a < 0.5) discard_fragment();
	}
	#else
	fragment void main0() {}
	#endif
	)";

	inline constexpr const char* vertexSource = R"(using namespace metal;
	struct Input { float3 position [[attribute(0)]]; };
	struct Output { float4 position [[position]]; };
	vertex Output main0(Input input [[stage_in]], constant float4x4& mvp [[buffer(0)]]) { return {mvp * float4(input.position, 1.0)}; }
	)";

	inline constexpr const char* fragmentSource = R"(using namespace metal;
	fragment float4 main0() { return float4(0.0, 1.0, 1.0, 1.0); }
	)";

	inline constexpr const char* guiVertexShaderSource = R"(
	#include <metal_stdlib>
	using namespace metal;
	struct VertexInput { float2 position [[attribute(0)]]; float2 uv [[attribute(1)]]; };
	struct VertexOutput { float4 position [[position]]; float2 uv; };
	vertex VertexOutput main0(VertexInput input [[stage_in]], constant float2& scale [[buffer(0)]]) {
		VertexOutput output;
		output.position = float4(input.position * scale + float2(-1.0, 1.0), 0.0, 1.0);
		output.uv = input.uv;
		return output;
	}
	)";

	inline constexpr const char* guiFragmentShaderSource = R"(
	#include <metal_stdlib>
	using namespace metal;
	struct FragmentInput { float4 position [[position]]; float2 uv; };
	fragment float4 main0(FragmentInput input [[stage_in]],
	texture2d<float> image [[texture(0)]], sampler imageSampler [[sampler(0)]]) {
		return image.sample(imageSampler, input.uv);
	}
	)";

	inline const std::string waterSpectrumSource = R"(
	#define SAMPLED_MODIFIER 1
	struct OceanCoordinates { float2 first; float2 next; float fraction; };
	OceanCoordinates PrepareOceanSample(float4 data) {
		uint first = uint(floor(data.z)) % 64u;
		uint next = (first + 1u) % 64u;
		float2 inside = fract(data.xy) * 128.0 + 1.5;
		float2 inverseDimensions = float2(1.0 / 3120.0, 1.0 / 1040.0);
		OceanCoordinates coordinates;
		coordinates.first = (130.0 * float2(first % 8u, first / 8u) + inside) * inverseDimensions;
		coordinates.next = (130.0 * float2(next % 8u, next / 8u) + inside) * inverseDimensions;
		coordinates.fraction = fract(data.z);
		return coordinates;
	}
	float3 OceanSample(texture2d<float> atlas, OceanCoordinates coordinates, int plane, float lod) {
		constexpr sampler linearSampler(coord::normalized, filter::linear, mip_filter::linear);
		float2 offset = float2(float(plane) * 8.0 * 130.0 * (1.0 / 3120.0), 0.0);
		float3 left = atlas.sample(linearSampler, coordinates.first + offset, level(lod)).rgb;
		float3 right = atlas.sample(linearSampler, coordinates.next + offset, level(lod)).rgb;
		return mix(left, right, coordinates.fraction) * 2.0 - 1.0;
	}
	)";

	inline const std::string waterVertexModifierSource = waterSpectrumSource + R"(
	void ModifySampledVertex(thread float3& position, float time, float4x4 model, texture2d<float> atlas, thread float4& data) {
		float2 wind = float2(WIND_X, WIND_Y);
		float2 across = float2(-wind.y, wind.x);
		float2 world = (model * float4(position, 1.0)).xy;
		float height = length(model[2].xyz) * 0.5;
		data = float4(float2(dot(world, wind), dot(world, across)) / PATCH_METRES,
		fract(time * sqrt(160.0 / PATCH_METRES) / 16.0) * 64.0, height / PATCH_METRES);
		OceanCoordinates coordinates = PrepareOceanSample(data);
		position.z += 0.5 * OceanSample(atlas, coordinates, 0, 0.0).r;
		if (CHOP != 0.0) {
			float2 horizontal = height * CHOP * (wind * OceanSample(atlas, coordinates, 1, 0.0).r + across * OceanSample(atlas, coordinates, 2, 0.0).r);
			position.x += dot(horizontal, model[0].xy) / max(dot(model[0].xyz, model[0].xyz), 1e-12);
			position.y += dot(horizontal, model[1].xy) / max(dot(model[1].xyz, model[1].xyz), 1e-12);
		}
	}
	)";

	inline const std::string waterSurfaceSource = waterSpectrumSource + R"(
	void ModifyDepthSurface(thread float3& albedo, thread float3& normal, thread float& roughness, thread float3& radiance, thread float3& absorption,
	float3 position, float3 view, float opaqueDistance, constant float4* parameters, constant FrameUniforms& frame,
	texture2d<float> atlas, float4 data) {
		float4 shoreline = parameters[0];
		float footprint = max(length(dfdx(data.xy)), length(dfdy(data.xy))) * 128.0;
		float lod = clamp(log2(max(footprint, 1.0)), 0.0, 1.0);
		float scale = 64.0 * data.w;
		OceanCoordinates coordinates = PrepareOceanSample(data);
		float2 dz = OceanSample(atlas, coordinates, 0, lod).gb * scale;
		float2 dx = float2(0.0, 0.0), dy = float2(0.0, 0.0);
		if (parameters[1].z != 0.0) {
			dx = OceanSample(atlas, coordinates, 1, lod).gb * scale * parameters[1].z;
			dy = OceanSample(atlas, coordinates, 2, lod).gb * scale * parameters[1].z;
		}
		float3 waveNormal = cross(float3(1.0 + dx.x, dy.x, dz.x), float3(dx.y, 1.0 + dy.y, dz.y));
		float2 wind = parameters[1].xy;
		float2 xy = wind * waveNormal.x + float2(-wind.y, wind.x) * waveNormal.y;
		float detail = 1.0 - smoothstep(2.0, 10.0, footprint);
		normal = normalize(float3(xy * detail, max(waveNormal.z, 0.01)));
		float rippleTime = frame.modifierTime.x;
		float3 waterColor = albedo;
		float contactFilter = fwidth(opaqueDistance);
		float foam = 0.0;
		if (shoreline.z > 0.5 && shoreline.x > 0.0) {
			float pulse = sin(dot(position.xy, float2(3.2, 2.1)) - rippleTime * 4.0);
			float breakup = sin(dot(position.xy, float2(-4.1, 3.3)) + rippleTime * 3.1);
			float width = shoreline.x * (0.75 + 0.16 * pulse + 0.09 * breakup);
			float contact = 1.0 - smoothstep(width * 0.35, width + min(contactFilter, width * 0.25), opaqueDistance);
			foam = contact * (0.53 + 0.19 * pulse + 0.17 * breakup);
		}
		albedo = mix(waterColor * 0.25, mix(waterColor, float3(1.0), 0.48), foam);
		absorption = (1.0 - saturate(waterColor)) * shoreline.w + foam * 100.0;
		roughness = mix(roughness, 0.65, foam);
		float grazing = 1.0 - saturate(dot(normal, view));
		float grazingSquared = grazing * grazing;
		float fresnel = 0.02 + 0.98 * (grazingSquared * grazingSquared * grazing);
		float3 reflected = reflect(-view, normal);
		float horizon = 1.0 - saturate(reflected.z);
		radiance = AmbientLight(reflected, frame) * ((0.4 + 0.6 * horizon) * fresnel * (1.0 - foam) * 0.2);
	}
	)";
}
