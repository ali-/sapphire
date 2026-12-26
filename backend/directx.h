#pragma once
#include <SDL3/SDL_gpu.h>
#include <cstring>
#include <string>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxcapi.h>
#include <wrl/client.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <new>
#include <cstdint>
#include <limits>
#include <cmath>
#undef near
#undef far

namespace Sapphire::Graphics::RayTracing {
	struct Context {
		Microsoft::WRL::ComPtr<ID3D12Device5> device;
		Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
		Microsoft::WRL::ComPtr<ID3D12Fence> fence;
		Microsoft::WRL::ComPtr<ID3D12RootSignature> lightingRoot;
		Microsoft::WRL::ComPtr<ID3D12PipelineState> lightingPipeline;
		HANDLE completionEvent = nullptr;
		std::uint64_t fenceValue = 0;
		~Context() {
			if (completionEvent) CloseHandle(completionEvent);
		}
	};

	Context* CreateContext() {
		Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
		if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(factory.GetAddressOf())))) return nullptr;
		Context* context = new (std::nothrow) Context{};
		if (!context) return nullptr;
		for (UINT index = 0; ; ++index) {
			Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
			if (factory->EnumAdapterByGpuPreference(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(adapter.GetAddressOf())) == DXGI_ERROR_NOT_FOUND) break;
			if (!adapter) break;
			Microsoft::WRL::ComPtr<ID3D12Device5> device;
			if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(device.GetAddressOf())))) continue;
			D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
			if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options))) || options.RaytracingTier < D3D12_RAYTRACING_TIER_1_1) continue;
			context->device = device;
			break;
		}
		if (!context->device) {
			delete context;
			return nullptr;
		}
		D3D12_COMMAND_QUEUE_DESC queue{};
		queue.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (FAILED(context->device->CreateCommandQueue(&queue, IID_PPV_ARGS(context->queue.GetAddressOf()))) || FAILED(context->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(context->fence.GetAddressOf())))) {
			delete context;
			return nullptr;
		}
		context->completionEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (!context->completionEvent) {
			delete context;
			return nullptr;
		}
		return context;
	}

	void DestroyContext(Context* context) {
		delete context;
	}

	struct Geometry {
		Microsoft::WRL::ComPtr<ID3D12Resource> vertices;
		Microsoft::WRL::ComPtr<ID3D12Resource> indices;
		Microsoft::WRL::ComPtr<ID3D12Resource> structure;
		Microsoft::WRL::ComPtr<ID3D12Resource> scene;
		Microsoft::WRL::ComPtr<ID3D12Resource> triangleBuffer;
		Microsoft::WRL::ComPtr<ID3D12Resource> lightBuffer;
	};

	Microsoft::WRL::ComPtr<ID3D12Resource> CreateBuffer(Context* context, std::uint64_t size, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
		Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
		if (!size) return buffer;
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = heapType;
		D3D12_RESOURCE_DESC description{};
		description.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		description.Width = size;
		description.Height = 1;
		description.DepthOrArraySize = 1;
		description.MipLevels = 1;
		description.SampleDesc.Count = 1;
		description.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		description.Flags = flags;
		context->device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &description, state, nullptr, IID_PPV_ARGS(buffer.GetAddressOf()));
		return buffer;
	}

	Geometry* CreateGeometry(Context* context, const float* positions, std::size_t vertexCount, const std::uint32_t* indices, std::size_t indexCount) {
		if (!context || !positions || !indices || !vertexCount || !indexCount || indexCount % 3 || vertexCount > UINT_MAX || indexCount > UINT_MAX) return nullptr;
		if (vertexCount > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float)) || indexCount > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) return nullptr;
		for (std::size_t index = 0; index < indexCount; ++index) if (indices[index] >= vertexCount) return nullptr;
		for (std::size_t index = 0; index < vertexCount * 3; ++index) if (!std::isfinite(positions[index])) return nullptr;
		Geometry* geometry = new (std::nothrow) Geometry{};
		if (!geometry) return nullptr;
		geometry->vertices = CreateBuffer(context, vertexCount * 3 * sizeof(float), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
		geometry->indices = CreateBuffer(context, indexCount * sizeof(std::uint32_t), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
		void* mapped = nullptr;
		D3D12_RANGE readRange{};
		if (!geometry->vertices || !geometry->indices || FAILED(geometry->vertices->Map(0, &readRange, &mapped))) {
			delete geometry;
			return nullptr;
		}
		std::memcpy(mapped, positions, vertexCount * 3 * sizeof(float));
		geometry->vertices->Unmap(0, nullptr);
		if (FAILED(geometry->indices->Map(0, &readRange, &mapped))) {
			delete geometry;
			return nullptr;
		}
		std::memcpy(mapped, indices, indexCount * sizeof(std::uint32_t));
		geometry->indices->Unmap(0, nullptr);
		D3D12_RAYTRACING_GEOMETRY_DESC triangles{};
		triangles.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
		triangles.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
		triangles.Triangles.VertexBuffer = {geometry->vertices->GetGPUVirtualAddress(), 3 * sizeof(float)};
		triangles.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
		triangles.Triangles.VertexCount = static_cast<UINT>(vertexCount);
		triangles.Triangles.IndexBuffer = geometry->indices->GetGPUVirtualAddress();
		triangles.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
		triangles.Triangles.IndexCount = static_cast<UINT>(indexCount);
		D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
		build.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
		build.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
		build.Inputs.NumDescs = 1;
		build.Inputs.pGeometryDescs = &triangles;
		build.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
		D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sizes{};
		context->device->GetRaytracingAccelerationStructurePrebuildInfo(&build.Inputs, &sizes);
		geometry->structure = CreateBuffer(context, sizes.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		auto scratch = CreateBuffer(context, sizes.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
		Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList4> commands;
		if (!geometry->structure || !scratch || FAILED(context->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(allocator.GetAddressOf()))) || FAILED(context->device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(commands.GetAddressOf())))) {
			delete geometry;
			return nullptr;
		}
		build.DestAccelerationStructureData = geometry->structure->GetGPUVirtualAddress();
		build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
		commands->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
		D3D12_RESOURCE_BARRIER barrier{};
		barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		barrier.UAV.pResource = geometry->structure.Get();
		commands->ResourceBarrier(1, &barrier);
		D3D12_RAYTRACING_INSTANCE_DESC instance{};
		instance.Transform[0][0] = 1.0f;
		instance.Transform[1][1] = 1.0f;
		instance.Transform[2][2] = 1.0f;
		instance.InstanceMask = 255;
		instance.AccelerationStructure = geometry->structure->GetGPUVirtualAddress();
		auto instances = CreateBuffer(context, sizeof(instance), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
		if (!instances || FAILED(instances->Map(0, &readRange, &mapped))) {
			delete geometry;
			return nullptr;
		}
		std::memcpy(mapped, &instance, sizeof(instance));
		instances->Unmap(0, nullptr);
		D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC sceneBuild{};
		sceneBuild.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
		sceneBuild.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
		sceneBuild.Inputs.NumDescs = 1;
		sceneBuild.Inputs.InstanceDescs = instances->GetGPUVirtualAddress();
		D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sceneSizes{};
		context->device->GetRaytracingAccelerationStructurePrebuildInfo(&sceneBuild.Inputs, &sceneSizes);
		geometry->scene = CreateBuffer(context, sceneSizes.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		auto sceneScratch = CreateBuffer(context, sceneSizes.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		if (!geometry->scene || !sceneScratch) {
			delete geometry;
			return nullptr;
		}
		sceneBuild.DestAccelerationStructureData = geometry->scene->GetGPUVirtualAddress();
		sceneBuild.ScratchAccelerationStructureData = sceneScratch->GetGPUVirtualAddress();
		commands->BuildRaytracingAccelerationStructure(&sceneBuild, 0, nullptr);
		barrier.UAV.pResource = geometry->scene.Get();
		commands->ResourceBarrier(1, &barrier);
		if (FAILED(commands->Close())) {
			delete geometry;
			return nullptr;
		}
		ID3D12CommandList* submitted[] = {commands.Get()};
		context->queue->ExecuteCommandLists(1, submitted);
		const auto value = ++context->fenceValue;
		if (FAILED(context->queue->Signal(context->fence.Get(), value)) || FAILED(context->fence->SetEventOnCompletion(value, context->completionEvent)) || WaitForSingleObject(context->completionEvent, INFINITE) != WAIT_OBJECT_0) {
			delete geometry;
			return nullptr;
		}
		return geometry;
	}

	void DestroyGeometry(Geometry* geometry) {
		delete geometry;
	}
}

namespace Sapphire::Graphics {
	struct GPUBackend { const char* driver; SDL_GPUShaderFormat shaderFormat; };
	inline constexpr GPUBackend gpuBackend{"direct3d12", SDL_GPU_SHADERFORMAT_DXIL};
	struct ShaderCode {
		const Uint8* bytes = nullptr;
		std::size_t size = 0;
		Microsoft::WRL::ComPtr<IDxcBlob> bytecode;
	};
	static Microsoft::WRL::ComPtr<IDxcBlob> CompileShader(const char* source, const wchar_t* profile) {
		using Microsoft::WRL::ComPtr;
		static thread_local ComPtr<IDxcCompiler3> compiler;
		if (!compiler && FAILED(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(compiler.GetAddressOf())))) {
			SDL_SetError("Could not initialize DirectX Shader Compiler");
			return {};
		}
		const DxcBuffer input{source, std::strlen(source), DXC_CP_UTF8};
		const wchar_t* arguments[] = {L"-E", L"main0", L"-T", profile, L"-HV", L"2021", L"-Zpc"};
		ComPtr<IDxcResult> result;
		if (FAILED(compiler->Compile(&input, arguments, SDL_arraysize(arguments), nullptr, IID_PPV_ARGS(result.GetAddressOf())))) {
			SDL_SetError("DirectX Shader Compiler could not process shader source");
			return {};
		}
		ComPtr<IDxcBlob> bytecode;
		HRESULT status;
		if (FAILED(result->GetStatus(&status)) || FAILED(status) || FAILED(result->GetResult(bytecode.GetAddressOf()))) {
			ComPtr<IDxcBlobUtf8> errors;
			result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(errors.GetAddressOf()), nullptr);
			SDL_SetError("HLSL compilation failed: %s", errors && errors->GetStringLength() ? errors->GetStringPointer() : "no compiler diagnostics");
		}
		return bytecode;
	}
	static ShaderCode PrepareShaderCode(const char* source, const wchar_t* profile) {
		ShaderCode shader;
		shader.bytecode = CompileShader(source, profile);
		if (shader.bytecode) {
			shader.bytes = static_cast<const Uint8*>(shader.bytecode->GetBufferPointer());
			shader.size = shader.bytecode->GetBufferSize();
		}
		return shader;
	}
}



namespace Sapphire::Graphics::RayTracing {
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

	bool TraceLighting(Context* context, Geometry* geometry, const SurfaceSample* surfaces, std::size_t count, const TriangleSurface* triangles, std::size_t triangleCount, const TraceLight* lights, std::size_t lightCount, std::uint32_t samples, std::uint32_t seed, LightingResult* output) {
		if (!context || !geometry || !surfaces || !output || !count || !triangles || !triangleCount || !samples || (lightCount && !lights)) return false;
		if (count > std::size_t(65535) * 64 || triangleCount > UINT_MAX || lightCount > UINT_MAX || count > std::numeric_limits<std::size_t>::max() / sizeof(LightingResult) || triangleCount > std::numeric_limits<std::size_t>::max() / sizeof(TriangleSurface) || lightCount > std::numeric_limits<std::size_t>::max() / sizeof(TraceLight)) return false;
		if (!context->lightingPipeline) {
			const char* source = R"(
				struct Surface { float4 position; float4 normal; };
				struct Triangle { float4 normal; float4 diffuse; float4 parameters; float4 emission; };
				struct Light { float4 positionRange; float4 directionType; float4 colorIntensity; float4 shape; uint4 flags; };
				struct Result { float4 radiance; float4 mask; float4 indirect; };
				StructuredBuffer<Surface> surfaces : register(t0);
				RaytracingAccelerationStructure geometry : register(t1);
				StructuredBuffer<Triangle> triangles : register(t2);
				StructuredBuffer<Light> lights : register(t3);
				RWStructuredBuffer<Result> output : register(u0);
				cbuffer Arguments : register(b0) { uint lightCount; uint sampleCount; uint seed; uint triangleCount; uint surfaceCount; };
				float Random(inout uint state) {
					state = state * 747796405u + 2891336453u;
					uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
					return float((word >> 22u) ^ word) * (1.0 / 4294967296.0);
				}
				float3 Hemisphere(float3 n, inout uint state) {
					float a = 6.28318530718 * Random(state);
					float r = sqrt(Random(state));
					float3 tangent = normalize(cross(abs(n.z) < 0.999 ? float3(0,0,1) : float3(0,1,0), n));
					return tangent * (r * cos(a)) + cross(n,tangent) * (r * sin(a)) + n * sqrt(max(0.0,1.0-r*r));
				}
				bool Trace(float3 origin, float3 direction, float distance, bool anyHit, out float hitDistance, out uint primitive) {
					RayDesc ray;
					ray.Origin = origin;
					ray.Direction = direction;
					ray.TMin = 0.0;
					ray.TMax = distance;
					RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
					query.TraceRayInline(geometry, anyHit ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 255, ray);
					query.Proceed();
					bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
					hitDistance = hit ? query.CommittedRayT() : -1.0;
					primitive = hit ? query.CommittedPrimitiveIndex() : 0xffffffffu;
					return hit;
				}
				float3 Direct(float3 position, float3 normal, inout uint state, inout float4 mask, bool primary, float2 stratum) {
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
							float hitDistance;
							uint primitive;
							if (Trace(position + normal * epsilon, directional ? normalize(direction + disk) : normalize(toLight + disk), directional ? 1e20 : max(length(toLight + disk) - epsilon, epsilon), true, hitDistance, primitive)) continue;
						}
						if (primary && light.flags.z < 4u) mask[light.flags.z] += 1.0;
						result += light.colorIntensity.rgb * (light.colorIntensity.w * attenuation * cosine * 0.31830988618);
					}
					return result;
				}
				[numthreads(64,1,1)]
				void main0(uint index : SV_DispatchThreadID) {
					if (index >= surfaceCount) return;
					uint state = (index + 1u) * 9781u ^ seed;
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
						float viewDistance;
						if (!Trace(startPosition, startNormal, 1e20, false, viewDistance, capturePrimitive) || capturePrimitive >= triangleCount) {
							Result missed;
							missed.radiance = 0.0;
							missed.mask = 0.0;
							missed.indirect = 0.0;
							output[index] = missed;
							return;
						}
						startPosition += startNormal * viewDistance;
						float3 surfaceNormal = normalize(triangles[capturePrimitive].normal.xyz);
						startNormal = dot(surfaceNormal, startNormal) > 0.0 ? -surfaceNormal : surfaceNormal;
					}
					for (uint sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
						float3 position = startPosition;
						float3 normal = startNormal;
						float3 throughput = 1.0;
						float2 stratum = frac(rotation + float(sampleIndex) * float2(0.7548776662, 0.5698402910));
						for (uint bounce = 0; bounce < 4; ++bounce) {
							if (bounce) accumulated += throughput * Direct(position, normal, state, mask, false, stratum);
							else if (!indirect) direct += Direct(position, normal, state, mask, true, stratum);
							if (bounce == 3) break;
							float epsilon = max(0.000001, max(abs(position.x), max(abs(position.y), abs(position.z))) * 0.00000024);
							float3 origin = position + normal * epsilon;
							float3 direction = Hemisphere(normal, state);
							float hitDistance;
							uint primitive;
							if (!Trace(origin, direction, 1e20, false, hitDistance, primitive) || primitive >= triangleCount) break;
							Triangle surface = triangles[primitive];
							position = origin + direction * hitDistance;
							normal = normalize(surface.normal.xyz);
							if (dot(normal, direction) > 0.0) normal = -normal;
							if (dot(surface.normal.xyz, direction) < 0.0) accumulated += throughput * surface.emission.rgb;
							float metallic = clamp(surface.parameters.y, 0.0, 1.0);
							float3 f0 = lerp(float3(0.04, 0.04, 0.04), surface.diffuse.rgb, metallic);
							throughput *= (1.0 - f0) * (1.0 - metallic) * surface.diffuse.rgb;
							if (max(throughput.x, max(throughput.y, throughput.z)) <= 0.0) break;
						}
					}
					Result result;
					result.radiance = float4((direct + accumulated) / float(sampleCount), 1.0);
					result.indirect = float4(accumulated / float(sampleCount), 0.0);
					result.mask = capture ? float4(asfloat(capturePrimitive), 1.0, 0.0, 0.0) : mask / float(sampleCount);
					output[index] = result;
				}
			)";
			auto shader = CompileShader(source, L"cs_6_5");
			if (!shader) return false;
			D3D12_ROOT_PARAMETER parameters[6]{};
			for (UINT index = 0; index < 4; ++index) {
				parameters[index].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
				parameters[index].Descriptor.ShaderRegister = index;
			}
			parameters[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
			parameters[4].Descriptor.ShaderRegister = 0;
			parameters[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
			parameters[5].Constants.Num32BitValues = 5;
			parameters[5].Constants.ShaderRegister = 0;
			D3D12_ROOT_SIGNATURE_DESC root{};
			root.NumParameters = 6;
			root.pParameters = parameters;
			Microsoft::WRL::ComPtr<ID3DBlob> serialized;
			if (FAILED(D3D12SerializeRootSignature(&root, D3D_ROOT_SIGNATURE_VERSION_1, serialized.GetAddressOf(), nullptr))) return false;
			if (FAILED(context->device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(), IID_PPV_ARGS(context->lightingRoot.ReleaseAndGetAddressOf())))) return false;
			D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline{};
			pipeline.pRootSignature = context->lightingRoot.Get();
			pipeline.CS = {shader->GetBufferPointer(), shader->GetBufferSize()};
			if (FAILED(context->device->CreateComputePipelineState(&pipeline, IID_PPV_ARGS(context->lightingPipeline.GetAddressOf())))) return false;
		}
		TraceLight empty{};
		const void* sources[] = {surfaces, triangles, lightCount ? lights : &empty};
		const std::size_t lengths[] = {count * sizeof(SurfaceSample), triangleCount * sizeof(TriangleSurface), (lightCount ? lightCount : 1) * sizeof(TraceLight)};
		Microsoft::WRL::ComPtr<ID3D12Resource> surfaceBuffer;
		Microsoft::WRL::ComPtr<ID3D12Resource>* inputs[] = {&surfaceBuffer, &geometry->triangleBuffer, &geometry->lightBuffer};
		D3D12_RANGE unread{};
		for (unsigned index = 0; index < 3; ++index) {
			auto& input = *inputs[index];
			if (input) continue;
			input = CreateBuffer(context, lengths[index], D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
			void* mapped = nullptr;
			if (!input || FAILED(input->Map(0, &unread, &mapped))) return false;
			std::memcpy(mapped, sources[index], lengths[index]);
			input->Unmap(0, nullptr);
		}
		auto result = CreateBuffer(context, count * sizeof(LightingResult), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		auto readback = CreateBuffer(context, count * sizeof(LightingResult), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
		Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
		Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
		if (!result || !readback || FAILED(context->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(allocator.GetAddressOf()))) || FAILED(context->device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), context->lightingPipeline.Get(), IID_PPV_ARGS(commands.GetAddressOf())))) return false;
		commands->SetComputeRootSignature(context->lightingRoot.Get());
		commands->SetComputeRootShaderResourceView(0, surfaceBuffer->GetGPUVirtualAddress());
		commands->SetComputeRootShaderResourceView(1, geometry->scene->GetGPUVirtualAddress());
		commands->SetComputeRootShaderResourceView(2, geometry->triangleBuffer->GetGPUVirtualAddress());
		commands->SetComputeRootShaderResourceView(3, geometry->lightBuffer->GetGPUVirtualAddress());
		commands->SetComputeRootUnorderedAccessView(4, result->GetGPUVirtualAddress());
		const std::uint32_t parameters[] = {static_cast<std::uint32_t>(lightCount), samples, seed, static_cast<std::uint32_t>(triangleCount), static_cast<std::uint32_t>(count)};
		commands->SetComputeRoot32BitConstants(5, 5, parameters, 0);
		commands->Dispatch(static_cast<UINT>((count + 63) / 64), 1, 1);
		D3D12_RESOURCE_BARRIER barrier{};
		barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		barrier.Transition.pResource = result.Get();
		barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
		barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
		barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
		commands->ResourceBarrier(1, &barrier);
		commands->CopyResource(readback.Get(), result.Get());
		if (FAILED(commands->Close())) return false;
		ID3D12CommandList* submitted[] = {commands.Get()};
		context->queue->ExecuteCommandLists(1, submitted);
		const auto value = ++context->fenceValue;
		if (FAILED(context->queue->Signal(context->fence.Get(), value)) || FAILED(context->fence->SetEventOnCompletion(value, context->completionEvent)) || WaitForSingleObject(context->completionEvent, INFINITE) != WAIT_OBJECT_0) return false;
		void* mapped = nullptr;
		D3D12_RANGE range{0, count * sizeof(LightingResult)};
		if (FAILED(readback->Map(0, &range, &mapped))) return false;
		std::memcpy(output, mapped, count * sizeof(LightingResult));
		readback->Unmap(0, &unread);
		return true;
	}
}

namespace Sapphire::Graphics::Shaders {
	inline const std::string materialBlendPreamble = R"(
	#define ALIGNED_BLEND 1
	#undef MaterialTexture
	#undef SAMPLE_SURFACE
	#define MaterialTexture Texture2DArray<float4>
	#define MaterialSampler SamplerState
	#define MATERIAL_MIX lerp
	#define SAMPLE_SURFACE(map, s, uv, n, dx, dy, isNormal) SampleMaterial(map, s, uv, n, dx, dy, isNormal)
	#ifdef MATERIAL_VERTEX
	#define MATERIAL_SAMPLE(map, s, uv, layer, dx, dy) map.SampleLevel(s, float3(uv, layer), 0.0)
	#else
	#define MATERIAL_SAMPLE(map, s, uv, layer, dx, dy) map.SampleGrad(s, float3(uv, layer), dx, dy)
	#endif
	float3 MaterialWorldNormal(float3 n, float4x4 model) {
		float3 x = mul(model, float4(1.0,0.0,0.0,0.0)).xyz;
		float3 y = mul(model, float4(0.0,1.0,0.0,0.0)).xyz;
		float3 z = mul(model, float4(0.0,0.0,1.0,0.0)).xyz;
		float3 value = cross(y,z) * n.x + cross(z,x) * n.y + cross(x,y) * n.z;
		value *= dot(x,cross(y,z)) < 0.0 ? -1.0 : 1.0;
		return value * rsqrt(max(dot(value,value),1e-20));
	}
	)";
	inline const std::string materialShaderDefaults = R"(
	#ifndef MaterialTexture
	#define MaterialTexture Texture2D<float4>
	#endif
	#ifndef SAMPLE_SURFACE
	#ifdef MATERIAL_VERTEX
	#define SAMPLE_SURFACE(map, s, uv, n, dx, dy, isNormal) map.SampleLevel(s, uv, 0.0)
	#else
	#define SAMPLE_SURFACE(map, s, uv, n, dx, dy, isNormal) map.SampleGrad(s, uv, dx, dy)
	#endif
	#endif
	)";

	inline const std::string particleVertexModifierSource = "void ModifyVertex(inout float3 position, inout float3 normal, inout float4 color, float4 instanceData, float time, float4x4 model) { color *= instanceData; }";
	inline const std::string deformationShaderSource = R"(
	struct InstanceAxes { float3 x; float3 y; float3 z; };
	InstanceAxes PrepareInstanceAxes(float4 q) {
		float3 d = q.xyz * 2.0;
		float xx = q.x * d.x, yy = q.y * d.y, zz = q.z * d.z, xy = q.x * d.y, xz = q.x * d.z, yz = q.y * d.z, wx = q.w * d.x, wy = q.w * d.y, wz = q.w * d.z;
		InstanceAxes axes = {float3(1.0 - yy - zz, xy + wz, xz - wy), float3(xy - wz, 1.0 - xx - zz, yz + wx), float3(xz + wy, yz - wx, 1.0 - xx - yy)};
		return axes;
	}
	float3 InstanceRotate(float3 point, InstanceAxes axes) { return axes.x * point.x + axes.y * point.y + axes.z * point.z; }
	float3 InstanceNormal(float3 normal, float3 scale, InstanceAxes axes) {
		float3 inverseScale = select(abs(scale) > 0.0001, 1.0 / scale, 0.0);
		float3 result = InstanceRotate(normal * inverseScale, axes);
		float lengthSquared = dot(result, result);
		return lengthSquared > 0.0 ? result * rsqrt(lengthSquared) : (0.0).xxx;
	}

	float3 Deform(float3 position, float3 normal, float2 uv, float4 color, float4x4 model, float4 parameters, MaterialTexture heightMap, SamplerState heightSampler, MaterialTexture maskMap, SamplerState maskSampler) {
		if (parameters.x != 0.0) position += normal * ((SAMPLE_SURFACE(heightMap, heightSampler, uv, MaterialWorldNormal(normal, model), float2(0.0,0.0), float2(0.0,0.0), false).r - 0.5) * SAMPLE_SURFACE(maskMap, maskSampler, uv, MaterialWorldNormal(normal, model), float2(0.0,0.0), float2(0.0,0.0), false).r * parameters.x);
		return position;
	}
	#ifndef CUSTOM_MODIFIER
	void ModifyVertex(inout float3 position, inout float3 normal, inout float4 color, float4 instanceData, float time, float4x4 model) {}
	#endif
	)";

	inline const std::string meshVertexPreparationSource = R"(
	struct VertexInput { float3 position: TEXCOORD0; float3 normal: TEXCOORD1; float2 uv: TEXCOORD2; float4 color: TEXCOORD3; float2 lightingUV: TEXCOORD8;
		#if SKINNED
		uint4 boneIndices: TEXCOORD4; float4 boneWeights: TEXCOORD5;
		#endif
		#if INSTANCED
		float3 instancePosition: TEXCOORD4; float4 instanceRotation: TEXCOORD5; float3 instanceScale: TEXCOORD6; float4 instanceData: TEXCOORD7;
		#endif
	};
	void PrepareVertex(VertexInput input, float4 uvTransform, float4 displacementParameters, float4x4 model,
	#if SKINNED
	StructuredBuffer<float4x4> boneMatrices,
	#endif
	MaterialTexture heightMap, SamplerState heightSampler, MaterialTexture maskMap, SamplerState maskSampler,
	inout float3 position, inout float3 normal, inout float2 uv, inout float4 color, inout float4 instanceData) {
		uv = input.uv * uvTransform.xy + uvTransform.zw;
		float3 localPosition = input.position;
		normal = input.normal;
		color = input.color;
		#if SKINNED
		float4 skinnedPosition = (0.0).xxxx;
		float3 skinnedNormal = (0.0).xxx;
		for (uint influence = 0; influence < 4; ++influence) {
			float weight = input.boneWeights[influence];
			skinnedPosition += (mul(boneMatrices[input.boneIndices[influence]], float4(localPosition, 1.0))) * weight;
			skinnedNormal += (mul(boneMatrices[input.boneIndices[influence]], float4(normal, 0.0))).xyz * weight;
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
		instanceData = 0.0;
		#endif
		position = Deform(localPosition, normal, uv, color, model, displacementParameters, heightMap, heightSampler, maskMap, maskSampler);
	}
	)";

	inline const std::string vertexShaderSource = deformationShaderSource + meshVertexPreparationSource + R"(
	struct VertexOutput { float4 position: SV_Position; float2 uv : TEXCOORD0; float4 color : TEXCOORD1; float3 worldPosition : TEXCOORD2; float3 worldNormal : TEXCOORD3; float2 lightingUV : TEXCOORD10;
		#if CUSTOM_FRAGMENT_NORMAL
		float3 baseWorldPosition : TEXCOORD7;
		#endif
		#ifdef SAMPLED_MODIFIER
		float4 modifierData : TEXCOORD8;
		#endif
	};
	struct ObjectUniforms { float4x4 mvp; float4x4 model; float4x4 normal; float4 displacementParameters; float4 uvTransform; float4 modifierTime; };
	ConstantBuffer<ObjectUniforms> uniforms : register(b0, space1);
	MaterialTexture heightMap : register(t0, space0);
	SamplerState heightSampler : register(s0, space0);
	MaterialTexture maskMap : register(t1, space0);
	SamplerState maskSampler : register(s1, space0);
	#if SKINNED
	StructuredBuffer<float4x4> boneMatrices : register(t2, space0);
	#endif
	VertexOutput main0(VertexInput input

	) {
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
		output.baseWorldPosition = (mul(uniforms.model, float4(position, 1.0))).xyz;
		#endif
		#ifdef SAMPLED_MODIFIER
		ModifySampledVertex(position, uniforms.modifierTime.x, uniforms.model, heightMap, heightSampler, output.modifierData);
		#else
		ModifyVertex(position, localNormal, color, instanceData, uniforms.modifierTime.x, uniforms.model);
		#endif
		output.position = mul(uniforms.mvp, float4(position, 1.0));
		output.uv = uv;
		output.lightingUV = input.lightingUV;
		output.color = color;
		output.worldPosition = (mul(uniforms.model, float4(position, 1.0))).xyz;
		output.worldNormal = normalize((mul(uniforms.normal, float4(localNormal, 0.0))).xyz);
		return output;
	}
	)";

	inline const std::string fogCommonShaderSource = R"(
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
	float HeightFogProfileRay(float verticalDirection, float rayLength, FrameUniforms frame, float4 profile) {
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
	float HeightFogProfile(float3 position, FrameUniforms frame, float4 profile) {
		float3 ray = position - frame.cameraPosition.xyz;
		float rayLength = length(ray);
		return HeightFogProfileRay(ray.z / max(rayLength, 0.000001), rayLength, frame, profile);
	}

	float HeightFog(float3 position, FrameUniforms frame) {
		if (frame.fogParameters.z < 0.5) return 0.0;
		return HeightFogProfile(position, frame, float4(frame.fogHeightParameters.x, frame.fogHeightParameters.y, frame.fogHeightParameters.z, frame.fogParameters.y));
	}
	float3 AmbientLight(float3 direction, FrameUniforms frame) {
		return lerp(frame.ambientLightUp.rgb, frame.ambientLightDown.rgb, saturate(direction.z * 0.5 + 0.5)) * frame.ambientLightDown.a;
	}
	float3 DecodeColor(float3 color, FrameUniforms frame) {
		if (frame.fogHeightParameters.w < 0.5) color = select(color <= 0.04045, color / 12.92, pow((color + 0.055) / 1.055, 2.4));
		if (frame.toneParameters.y > 0.5) {
			color = min(color, (0.999).xxx);
			float3 a = color * 2.43 - 2.51;
			float3 b = color * 0.59 - 0.03;
			color = (-b - sqrt(max(b * b - 4.0 * a * color * 0.14, (0.0).xxx))) / (2.0 * a);
		}
		return color / max(frame.toneParameters.x, 0.0001);
	}
	float3 EncodeColor(float3 color, FrameUniforms frame, float2 pixelPosition) {
		color = max(color, (0.0).xxx) * frame.toneParameters.x;
		if (frame.toneParameters.y > 0.5) color = saturate(color * (2.51 * color + 0.03) / (color * (2.43 * color + 0.59) + 0.14));
		if (frame.fogHeightParameters.w < 0.5) color = select(color <= 0.0031308, color * 12.92, 1.055 * pow(color, (1.0 / 2.4)) - 0.055);
		uint2 pixel = uint2(pixelPosition);
		uint noiseBits = pixel.x * 0x8da6b343u ^ pixel.y * 0xd8163841u;
		noiseBits ^= noiseBits >> 16;
		noiseBits *= 0x7feb352du;
		noiseBits ^= noiseBits >> 15;
		float dither = (float(noiseBits & 0x00ffffffu) / 16777216.0 - 0.5) / 510.0;
		return max(color + dither, (0.0).xxx);
	}
	)";

	inline const std::string fogComputeShaderSource = fogCommonShaderSource + R"(
	struct FogDensityInputUniforms { float4 boundsMinimum; float4 boundsMaximum; float4 parameters; float4 grid; };
	struct FogComputeUniforms { FrameUniforms frame; uint4 densityInputCount; FogDensityInputUniforms densityInputs[5]; float4 sliceDistances[64]; };
	ConstantBuffer<FogComputeUniforms> uniforms : register(b0, space2);
	Texture3D<float4> densityMap0 : register(t0, space0);
	SamplerState densitySampler0 : register(s0, space0);
	Texture3D<float4> densityMap1 : register(t1, space0);
	SamplerState densitySampler1 : register(s1, space0);
	Texture3D<float4> densityMap2 : register(t2, space0);
	SamplerState densitySampler2 : register(s2, space0);
	Texture3D<float4> densityMap3 : register(t3, space0);
	SamplerState densitySampler3 : register(s3, space0);
	RWTexture3D<float4> fogOutput : register(u0, space1);
	[numthreads(8, 8, 1)]
	void main0(uint3 dispatchID : SV_DispatchThreadID) {
		uint2 gid = dispatchID.xy;
		FrameUniforms frame = uniforms.frame;
		uint2 gridSize = uint2(frame.fogVolumeParameters.zw);
		if (gid.x >= gridSize.x || gid.y >= gridSize.y) return;
		float2 uv = (float2(gid) + 0.5) / float2(gridSize);
		float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
		float3 ray = normalize(frame.cameraForward.xyz + frame.cameraRight.xyz * ndc.x * frame.fogViewParameters.x * frame.fogViewParameters.y + frame.cameraUp.xyz * ndc.y * frame.fogViewParameters.x);
		float nearClip = frame.fogViewParameters.z;
		float farClip = frame.fogViewParameters.w;
		uint sliceCount = max(uint(frame.fogSliceParameters.x), 1u);
		float previousDistance = nearClip;
		float previousFog[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
		float transmittance = 1.0;
		float3 scattering = (0.0).xxx;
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
					float3 coordinate = (position - source.boundsMinimum.xyz) / max(extent, (0.000001).xxx);
					if (all(coordinate >= (0.0).xxx) && all(coordinate <= (1.0).xxx)) {
						float density = 0.0;
						if (sourceIndex == 1) density = densityMap0.SampleLevel(densitySampler0, coordinate, 0.0).r;
						else if (sourceIndex == 2) density = densityMap1.SampleLevel(densitySampler1, coordinate, 0.0).r;
						else if (sourceIndex == 3) density = densityMap2.SampleLevel(densitySampler2, coordinate, 0.0).r;
						else if (sourceIndex == 4) density = densityMap3.SampleLevel(densitySampler3, coordinate, 0.0).r;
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
			fogOutput[uint3(gid, slice)] = float4(scattering, transmittance);
		}
	}
	)";

	inline const std::string fogBackgroundVertexShaderSource = R"(
	struct VertexOutput { float4 position: SV_Position; };
	VertexOutput main0(uint vertexId : SV_VertexID) {
		float2 positions[3] = {float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0)};
		VertexOutput output;
		output.position = float4(positions[vertexId], 1.0, 1.0);
		return output;
	}
	)";

	inline const std::string fogBackgroundFragmentShaderSource = fogCommonShaderSource + R"(
	struct BackgroundUniforms { float4 color; };
	ConstantBuffer<BackgroundUniforms> background : register(b0, space3);
	ConstantBuffer<FrameUniforms> frame : register(b1, space3);
	Texture3D<float4> fogVolumeMap : register(t0, space2);
	SamplerState fogVolumeSampler : register(s0, space2);
	float4 main0(float4 position : SV_Position) : SV_Target0 {
		float2 screenUV = position.xy / frame.fogScreenParameters.xy;
		float sliceCount = max(frame.fogSliceParameters.x, 1.0);
		float3 fogCoordinate = float3(screenUV, (sliceCount - 0.5) / sliceCount);
		float4 integratedFog = fogVolumeMap.Sample(fogVolumeSampler, fogCoordinate);
		float3 color = background.color.rgb * integratedFog.a + integratedFog.rgb;
		color = EncodeColor(color, frame, position.xy);
		return float4(color, 1.0);
	}
	)";

	inline const std::string fragmentShaderSource = fogCommonShaderSource + R"(
	struct FragmentInput { float4 position: SV_Position; float2 uv : TEXCOORD0; float4 color : TEXCOORD1; float3 worldPosition : TEXCOORD2; float3 worldNormal : TEXCOORD3; float2 lightingUV : TEXCOORD10;
		#if CUSTOM_FRAGMENT_NORMAL
		float3 baseWorldPosition : TEXCOORD7;
		#endif
		#ifdef SAMPLED_MODIFIER
		float4 modifierData : TEXCOORD8;
		#endif
	};
	struct FragmentUniforms { float4 lightingParameters; float4 baseColor; float4 surfaceParameters; float4 customData[4]; float4 probePosition; float4 probeExtent; float4 emissive; float4 probeParameters; float4 probeIrradiance[4]; };
	#ifndef CUSTOM_FRAGMENT_NORMAL
	void ModifyFragmentNormal(inout float3 normal, float3 baseWorldPosition, float3 worldPosition, float2 uv, float time) {}
	#endif
	ConstantBuffer<FragmentUniforms> uniforms : register(b0, space3);
	ConstantBuffer<FrameUniforms> frame : register(b1, space3);
	#define SAPPHIRE_LIGHT_REGISTER_INNER(slot) t##slot
	#define SAPPHIRE_LIGHT_REGISTER(slot) SAPPHIRE_LIGHT_REGISTER_INNER(slot)
	StructuredBuffer<SceneLight> sceneLights : register(SAPPHIRE_LIGHT_REGISTER(LIGHT_BUFFER_SLOT), space2);
	StructuredBuffer<uint> lightTiles : register(SAPPHIRE_LIGHT_REGISTER(LIGHT_TILE_SLOT), space2);
	StructuredBuffer<ShadowView> shadowViews : register(SAPPHIRE_LIGHT_REGISTER(SHADOW_VIEW_SLOT), space2);
	MaterialTexture image : register(t0, space2);
	SamplerState imageSampler : register(s0, space2);
	MaterialTexture normalMap : register(t1, space2);
	SamplerState normalSampler : register(s1, space2);
	MaterialTexture ormMap : register(t2, space2);
	SamplerState ormSampler : register(s2, space2);
	Texture3D<float4> fogVolumeMap : register(t3, space2);
	SamplerState fogVolumeSampler : register(s3, space2);
	Texture2D<float4> lightingMap : register(t4, space2);
	SamplerState lightingSampler : register(s4, space2);
	Texture2D<float4> shadowMaskMap : register(t5, space2);
	Texture2DArray<float> cascadeShadowMap : register(t6, space2);
	SamplerComparisonState shadowSampler : register(s6, space2);
	Texture2DArray<float> localShadowMap : register(t7, space2);
	TextureCubeArray<float4> reflectionMap : register(t8, space2);
	SamplerState reflectionSampler : register(s8, space2);
	float3 ReflectionLight(float3 position, float3 direction, float roughness, float scale) {
		float3 light = AmbientLight(direction, frame);
		if (uniforms.probePosition.w < 0.0) return light;
		float3 offset = position - uniforms.probePosition.xyz;
		float3 lookup = direction;
		if (all(abs(offset) < uniforms.probeExtent.xyz)) {
			float3 safe = select(abs(direction) < 1e-6, (1e-6).xxx, direction);
			float3 boundary = select(safe > 0.0, uniforms.probeExtent.xyz, -uniforms.probeExtent.xyz);
			float3 distances = (boundary - offset) / safe;
			lookup = offset + direction * min(distances.x, min(distances.y, distances.z));
		}
		return light + reflectionMap.SampleLevel(reflectionSampler, float4(lookup, uniforms.probePosition.w), roughness * uniforms.probeExtent.w).rgb * scale;
	}
	#if CUSTOM_DEPTH_SURFACE
	Texture2D<float> sceneDepth : register(t9, space2);
	Texture2D<float4> sceneColor : register(t10, space2);
	SamplerState sceneColorSampler : register(s10, space2);
	float ViewDepth(float2 uv) {
		float depth = sceneDepth.Load(int3(int2(saturate(uv) * (frame.fogScreenParameters.xy - 1.0)), 0));
		return frame.fogViewParameters.z * frame.fogViewParameters.w / (frame.fogViewParameters.w - depth * (frame.fogViewParameters.w - frame.fogViewParameters.z));
	}
	#endif
	float4 main0(FragmentInput input, bool frontFacing : SV_IsFrontFace) : SV_Target0 {
		uint materialFlags = uint(uniforms.lightingParameters.x);
		if (!frontFacing) materialFlags &= ~128u;
		bool twoSided = (materialFlags & 32u) != 0u;
		float2 duvdx = ddx(input.uv);
		float2 duvdy = ddy(input.uv);
		float3 normal = (materialFlags & 16u) != 0u ? (0.0).xxx : normalize(input.worldNormal);
		if ((materialFlags & 16u) == 0u && (materialFlags & 1u) != 0u) {
			float3 dpdx = ddx(input.worldPosition);
			float3 dpdy = ddy(input.worldPosition);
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
		if (texel.a < 0.5) discard;
		#endif
		float fog = 0.0;
		float3 fogScattering = (0.0).xxx;
		float fogTransmittance = 1.0;
		if (frame.fogVolumeParameters.x > 0.5) {
			float nearClip = frame.fogViewParameters.z;
			float farClip = frame.fogViewParameters.w;
			float rayLength = length(input.worldPosition - frame.cameraPosition.xyz);
			float depth = clamp(log(max(rayLength, nearClip) / nearClip) / log(farClip / nearClip), 0.0, 1.0);
			float sliceCount = max(frame.fogSliceParameters.x, 1.0);
			float sliceCoordinate = depth * ((sliceCount - 1.0) / sliceCount) + (0.5 / sliceCount);
			float2 screenUV = input.position.xy / frame.fogScreenParameters.xy;
			float4 integratedFog = fogVolumeMap.Sample(fogVolumeSampler, float3(screenUV, sliceCoordinate));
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
			float3 color = frame.fogVolumeParameters.x > 0.5 ? tint * fogTransmittance + fogScattering : lerp(tint, frame.fogColor.rgb, fog);
			return float4(EncodeColor(color, frame, input.position.xy) * coverage, opacity);
		}
		float3 albedo = input.color.rgb * texel.rgb * uniforms.baseColor.rgb;
		float3 orm = (materialFlags & 2u) != 0u ? SAMPLE_SURFACE(ormMap, ormSampler, input.uv, normalize(input.worldNormal), duvdx, duvdy, false).rgb : (1.0).xxx;
		float metallic = clamp(uniforms.baseColor.a * orm.b, 0.0, 1.0);
		float roughness = clamp(uniforms.surfaceParameters.x * orm.g, 0.045, 1.0);
		float3 view = frame.cameraPosition.xyz - input.worldPosition;
		view *= rsqrt(max(dot(view, view), 0.000001));
		float3 surfaceRadiance = (0.0).xxx;
		#if CUSTOM_DEPTH_SURFACE
		float2 screenUV = input.position.xy / frame.fogScreenParameters.xy;
		float surfaceViewDepth = frame.fogViewParameters.z * frame.fogViewParameters.w / (frame.fogViewParameters.w - input.position.z * (frame.fogViewParameters.w - frame.fogViewParameters.z));
		float viewCosine = max(dot(-view, frame.cameraForward.xyz), 0.0001);
		float opaqueDistance = max(ViewDepth(screenUV) - surfaceViewDepth, 0.0) / viewCosine;
		float3 absorption = (0.0).xxx;
		ModifyDepthSurface(albedo, normal, roughness, surfaceRadiance, absorption, input.worldPosition, view, opaqueDistance, uniforms.customData, frame
		#ifdef SAMPLED_MODIFIER
		, normalMap, normalSampler, input.modifierData
		#endif
		);
		normal = normalize(normal);
		roughness = clamp(roughness, 0.045, 1.0);
		float3 bend = normal - normalize(input.worldNormal);
		float2 refracted = screenUV + float2(dot(bend, frame.cameraRight.xyz), -dot(bend, frame.cameraUp.xyz)) * (0.05 * saturate(opaqueDistance * 0.25));
		float refractedDistance = (ViewDepth(refracted) - surfaceViewDepth) / viewCosine;
		if (refractedDistance < 0.0) {
			refracted = screenUV;
			refractedDistance = opaqueDistance;
		}
		float3 behind = sceneColor.SampleLevel(sceneColorSampler, refracted, 0.0).rgb;
		behind = DecodeColor(behind, frame);
		float3 transmittance = exp(-absorption * refractedDistance);
		float grazing = 1.0 - saturate(dot(normal, view));
		float3 transmitted = behind * transmittance * (0.98 - 0.98 * grazing * grazing * grazing * grazing * grazing);
		albedo *= 1.0 - transmittance;
		#endif
		if (twoSided && !frontFacing) normal = -normal;
		float ao = lerp(1.0, orm.r, uniforms.surfaceParameters.z);
		bool baked = (materialFlags & 128u) != 0u;
		float3 bakedLight = baked ? lightingMap.SampleLevel(lightingSampler, input.lightingUV, 0.0).rgb : (0.0).xxx;
		bool probed = !baked && uniforms.probePosition.w >= 0.0;
		float3 probeLight = probed ? max(uniforms.probeIrradiance[0].rgb + uniforms.probeIrradiance[1].rgb * normal.x + uniforms.probeIrradiance[2].rgb * normal.y + uniforms.probeIrradiance[3].rgb * normal.z, (0.0).xxx) : (0.0).xxx;
		float reflectionScale = baked || probed ? saturate(dot(baked ? bakedLight : probeLight, float3(0.2126, 0.7152, 0.0722)) / max(uniforms.probeParameters.x, 1e-4)) : 1.0;
		#if CUSTOM_DEPTH_SURFACE
		float3 color = albedo * AmbientLight(normal, frame) * ao * 0.2 + surfaceRadiance;
		#else
		float3 ambientReflectance = lerp((0.04).xxx, albedo, metallic);
		float ambientGrazing = 1.0 - saturate(dot(normal, view));
		ambientReflectance += (max((1.0 - roughness).xxx, ambientReflectance) - ambientReflectance) * (ambientGrazing * ambientGrazing * ambientGrazing * ambientGrazing * ambientGrazing);
		float3 color = (DiffuseColor(albedo, metallic) * (1.0 - ambientReflectance) * AmbientLight(normal, frame) + ambientReflectance * ReflectionLight(input.worldPosition, reflect(-view, normal), roughness, reflectionScale)) * ao + surfaceRadiance;
		#endif
		float3 geometricNormal = cross(ddx(input.worldPosition), ddy(input.worldPosition));
		geometricNormal *= rsqrt(max(dot(geometricNormal, geometricNormal), 1e-20));
		if (dot(geometricNormal, normal) < 0.0) geometricNormal = -geometricNormal;
		float4 shadowMask = float4(1.0, 1.0, 1.0, 1.0);
		if (baked) {
			color += DiffuseColor(albedo, metallic) * bakedLight * ao;
			shadowMask = shadowMaskMap.SampleLevel(lightingSampler, input.lightingUV, 0.0);
		}
		else if (probed) color += DiffuseColor(albedo, metallic) * probeLight * ao;
		bool tiled = frame.lightTiles.z != 0u;
		uint tile = tiled ? min(uint(input.position.y) / frame.lightTiles.w, frame.lightTiles.y - 1u) * frame.lightTiles.x + min(uint(input.position.x) / frame.lightTiles.w, frame.lightTiles.x - 1u) : 0u;
		uint lightOffset = tiled ? lightTiles[tile * 2u] : 0u;
		uint lightCount = tiled ? lightTiles[tile * 2u + 1u] : uint(frame.lightInfo.x);
		color += DirectLighting(sceneLights, lightTiles, shadowViews, cascadeShadowMap, localShadowMap, shadowSampler, lightOffset, lightCount, tiled, input.worldPosition, normal, geometricNormal, view, albedo, roughness, metallic, baked, shadowMask, frame.cameraPosition.xyz, frame.cameraForward.xyz);

		float3 emitted = color + (frontFacing ? uniforms.emissive.rgb : (0.0).xxx);
		color = frame.fogVolumeParameters.x > 0.5 ? color * fogTransmittance + fogScattering : lerp(color, frame.fogColor.rgb, fog);
		emitted = frame.fogVolumeParameters.x > 0.5 ? emitted * fogTransmittance + fogScattering : lerp(emitted, frame.fogColor.rgb, fog);
		#if CUSTOM_DEPTH_SURFACE
		color += transmitted;
		emitted += transmitted;
		#endif
		float3 encoded = EncodeColor(color, frame, input.position.xy);
		return float4(encoded * coverage + (EncodeColor(emitted, frame, input.position.xy) - encoded), opacity);
	}
	)";

	inline constexpr const char* lightingShaderPrelude = R"(
	#define LIGHT_BUFFER(T) StructuredBuffer<T>
	#define SHADOW_MAP Texture2DArray<float>
	#define SHADOW_SAMPLER SamplerComparisonState
	#define SHADOW_TAP(map, shadowSampler, uv, layer, depth) map.SampleCmpLevelZero(shadowSampler, float3(uv, float(layer)), depth)
	#define LIGHT_MUL(matrix, value) mul(matrix, value)
	)";

	inline constexpr const char* shadowFragmentShaderSource = R"(
	struct FragmentInput { float4 position : SV_Position; float2 uv : TEXCOORD0; float4 color : TEXCOORD1; float3 worldPosition : TEXCOORD2; float3 worldNormal : TEXCOORD3; };
	#if ALPHA_MASKED
	MaterialTexture image : register(t0, space2);
	SamplerState imageSampler : register(s0, space2);
	void main0(FragmentInput input) {
		if (SAMPLE_SURFACE(image, imageSampler, input.uv, normalize(input.worldNormal), float2(0.0,0.0), float2(0.0,0.0), false).a < 0.5) discard;
	}
	#else
	void main0() {}
	#endif
	)";

	inline constexpr const char* vertexSource = R"(	struct Input { float3 position: TEXCOORD0; };
	struct Output { float4 position: SV_Position; };
	cbuffer mvpBuffer : register(b0, space1) { float4x4 mvp; };
	Output main0(Input input) { Output output; output.position = mul(mvp, float4(input.position, 1.0)); return output; }
	)";

	inline constexpr const char* fragmentSource = R"(	float4 main0() : SV_Target0 { return float4(0.0, 1.0, 1.0, 1.0); }
	)";

	inline constexpr const char* guiVertexShaderSource = R"(
	struct VertexInput { float2 position: TEXCOORD0; float2 uv: TEXCOORD1; };
	struct VertexOutput { float4 position: SV_Position; float2 uv : TEXCOORD0; };
	cbuffer scaleBuffer : register(b0, space1) { float2 scale; };
	VertexOutput main0(VertexInput input) {
		VertexOutput output;
		output.position = float4(input.position * scale + float2(-1.0, 1.0), 0.0, 1.0);
		output.uv = input.uv;
		return output;
	}
	)";

	inline constexpr const char* guiFragmentShaderSource = R"(
	struct FragmentInput { float4 position: SV_Position; float2 uv : TEXCOORD0; };
	Texture2D<float4> image : register(t0, space2);
	SamplerState imageSampler : register(s0, space2);
	float4 main0(FragmentInput input) : SV_Target0 {
		return image.Sample(imageSampler, input.uv);
	}
	)";

	inline const std::string waterSpectrumSource = R"(
	#define SAMPLED_MODIFIER 1
	struct OceanCoordinates { float2 first; float2 next; float fraction; };
	OceanCoordinates PrepareOceanSample(float4 data) {
		uint first = uint(floor(data.z)) % 64u;
		uint next = (first + 1u) % 64u;
		float2 inside = frac(data.xy) * 128.0 + 1.5;
		float2 inverseDimensions = float2(1.0 / 3120.0, 1.0 / 1040.0);
		OceanCoordinates coordinates;
		coordinates.first = (130.0 * float2(first % 8u, first / 8u) + inside) * inverseDimensions;
		coordinates.next = (130.0 * float2(next % 8u, next / 8u) + inside) * inverseDimensions;
		coordinates.fraction = frac(data.z);
		return coordinates;
	}
	float3 OceanSample(Texture2D<float4> atlas, SamplerState linearSampler, OceanCoordinates coordinates, int plane, float lod) {
		float2 offset = float2(float(plane) * 8.0 * 130.0 * (1.0 / 3120.0), 0.0);
		float3 left = atlas.SampleLevel(linearSampler, coordinates.first + offset, lod).rgb;
		float3 right = atlas.SampleLevel(linearSampler, coordinates.next + offset, lod).rgb;
		return lerp(left, right, coordinates.fraction) * 2.0 - 1.0;
	}
	)";

	inline const std::string waterVertexModifierSource = waterSpectrumSource + R"(
	void ModifySampledVertex(inout float3 position, float time, float4x4 model, Texture2D<float4> atlas, SamplerState atlasSampler, inout float4 data) {
		float2 wind = float2(WIND_X, WIND_Y);
		float2 across = float2(-wind.y, wind.x);
		float2 world = (mul(model, float4(position, 1.0))).xy;
		float height = length(transpose(model)[2].xyz) * 0.5;
		data = float4(float2(dot(world, wind), dot(world, across)) / PATCH_METRES,
		frac(time * sqrt(160.0 / PATCH_METRES) / 16.0) * 64.0, height / PATCH_METRES);
		OceanCoordinates coordinates = PrepareOceanSample(data);
		position.z += 0.5 * OceanSample(atlas, atlasSampler, coordinates, 0, 0.0).r;
		if (CHOP != 0.0) {
			float2 horizontal = height * CHOP * (wind * OceanSample(atlas, atlasSampler, coordinates, 1, 0.0).r + across * OceanSample(atlas, atlasSampler, coordinates, 2, 0.0).r);
			position.x += dot(horizontal, transpose(model)[0].xy) / max(dot(transpose(model)[0].xyz, transpose(model)[0].xyz), 1e-12);
			position.y += dot(horizontal, transpose(model)[1].xy) / max(dot(transpose(model)[1].xyz, transpose(model)[1].xyz), 1e-12);
		}
	}
	)";

	inline const std::string waterSurfaceSource = waterSpectrumSource + R"(
	void ModifyDepthSurface(inout float3 albedo, inout float3 normal, inout float roughness, inout float3 radiance, inout float3 absorption,
	float3 position, float3 view, float opaqueDistance, float4 parameters[4], FrameUniforms frame,
	Texture2D<float4> atlas, SamplerState atlasSampler, float4 data) {
		float4 shoreline = parameters[0];
		float footprint = max(length(ddx(data.xy)), length(ddy(data.xy))) * 128.0;
		float lod = clamp(log2(max(footprint, 1.0)), 0.0, 1.0);
		float scale = 64.0 * data.w;
		OceanCoordinates coordinates = PrepareOceanSample(data);
		float2 dz = OceanSample(atlas, atlasSampler, coordinates, 0, lod).gb * scale;
		float2 dx = float2(0.0, 0.0), dy = float2(0.0, 0.0);
		if (parameters[1].z != 0.0) {
			dx = OceanSample(atlas, atlasSampler, coordinates, 1, lod).gb * scale * parameters[1].z;
			dy = OceanSample(atlas, atlasSampler, coordinates, 2, lod).gb * scale * parameters[1].z;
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
		albedo = lerp(waterColor * 0.25, lerp(waterColor, (1.0).xxx, 0.48), foam);
		absorption = (1.0 - saturate(waterColor)) * shoreline.w + foam * 100.0;
		roughness = lerp(roughness, 0.65, foam);
		float grazing = 1.0 - saturate(dot(normal, view));
		float grazingSquared = grazing * grazing;
		float fresnel = 0.02 + 0.98 * (grazingSquared * grazingSquared * grazing);
		float3 reflected = reflect(-view, normal);
		float horizon = 1.0 - saturate(reflected.z);
		radiance = AmbientLight(reflected, frame) * ((0.4 + 0.6 * horizon) * fresnel * (1.0 - foam) * 0.2);
	}
	)";
}
