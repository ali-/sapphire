#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>

namespace Sapphire::Graphics {
	bool PrepareTraceLight(const Object& object, const Light& light, RayTracing::TraceLight& record) {
		if (!light.enabled || !std::isfinite(light.intensity) || light.intensity <= 0.0f) return false;
		if (light.type != Light::Type::Directional && light.type != Light::Type::Point && light.type != Light::Type::Spot) return false;
		const auto position = object.transform.position;
		const auto color = light.color;
		if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z) || !std::isfinite(color.x) || !std::isfinite(color.y) || !std::isfinite(color.z)) return false;
		if (light.type != Light::Type::Directional && (!std::isfinite(light.range) || light.range <= 0.0f)) return false;
		Vector3 axes[3];
		Math::GetAxes(object.transform, axes);
		const auto direction = Math::Normalize(Math::Scale(axes[2], -1.0f));
		if (!std::isfinite(direction.x) || !std::isfinite(direction.y) || !std::isfinite(direction.z)) return false;
		const float outer = std::isfinite(light.outerSpotAngle) ? std::clamp(light.outerSpotAngle, 0.1f, 160.0f) : 30.0f;
		const float inner = std::isfinite(light.innerSpotAngle) ? std::clamp(light.innerSpotAngle, 0.1f, outer) : std::min(25.0f, outer);
		record = {
			{position.x, position.y, position.z, light.type == Light::Type::Directional ? 0.0f : light.range},
			{direction.x, direction.y, direction.z, static_cast<float>(light.type)},
			{std::max(color.x, 0.0f), std::max(color.y, 0.0f), std::max(color.z, 0.0f), light.intensity},
			{std::isfinite(light.radius) ? std::max(light.radius, 0.0f) : 0.0f, std::cos(inner * Math::degreesToRadians * 0.5f), std::cos(outer * Math::degreesToRadians * 0.5f), light.castShadows ? 1.0f : 0.0f}
		};
		return true;
	}

	std::vector<int> AssignShadowChannels(const std::vector<RayTracing::TraceLight>& lights) {
		std::vector<int> channels(lights.size(), -1);
		for (std::size_t index = 0; index < lights.size(); ++index) {
			if (lights[index].shape[3] <= 0.5f) continue;
			bool used[4]{};
			for (std::size_t other = 0; other < index; ++other) {
				if (channels[other] < 0) continue;
				const auto& a = lights[index];
				const auto& b = lights[other];
				const bool overlaps = a.directionType[3] < 0.5f || b.directionType[3] < 0.5f || Math::Length(Math::Subtract({a.positionRange[0], a.positionRange[1], a.positionRange[2]}, {b.positionRange[0], b.positionRange[1], b.positionRange[2]})) < a.positionRange[3] + b.positionRange[3];
				if (overlaps) used[channels[other]] = true;
			}
			for (int channel = 0; channel < 4; ++channel) if (!used[channel]) { channels[index] = channel; break; }
		}
		return channels;
	}

	SDL_GPUBuffer* CreateBuffer(SDL_GPUDevice* gpuDevice, SDL_GPUBufferUsageFlags usage, Uint32 size);
	SDL_GPUTexture* CreateTexture(SDL_GPUDevice* gpuDevice, int width, int height, const std::uint8_t* pixels);
	SDL_GPUTexture* CreateTexture(SDL_GPUDevice* gpuDevice, int width, int height, const std::uint8_t* pixels, bool srgb);
	SDL_GPUTexture* UploadTexture(SDL_GPUDevice* gpuDevice, int width, int height, const void* pixels, SDL_GPUTextureFormat format, Uint32 stride, Uint32 rowPitch = 0, bool mipmaps = false, bool masked = false, bool blended = false);
	SDL_GPUTexture* LoadTexture(std::string_view fileName, bool srgb, bool mipmaps, bool blended, bool singleChannel = false);
	inline bool linearOutput = false;
	SDL_GPUTexture* LoadTexture(std::string_view fileName);
	SDL_GPUTexture* LoadTexture(std::string_view fileName, bool srgb);
	SDL_GPUTexture* LoadTexture(std::string_view fileName, bool srgb, bool mipmaps);

	SDL_GPUTransferBuffer* CreateTransferBuffer(SDL_GPUDevice* device, Uint32 size);
	void ReleaseTransferBuffer(SDL_GPUDevice* device, SDL_GPUTransferBuffer* buffer);
	void ReleaseBuffer(SDL_GPUDevice* device, SDL_GPUBuffer* buffer);
	void ReleaseTexture(SDL_GPUDevice* device, SDL_GPUTexture* texture);
	void FlushUploads();
	void RecordUpload(Uint32 size);

	namespace {
		using namespace Math;
		using namespace Shaders;
		constexpr Uint32 fogSliceCount = 64;
		constexpr Uint32 fogMaxGridWidth = 240;
		constexpr Uint32 fogMaxGridHeight = 135;
		constexpr Uint32 maxFogDensityInputs = 4;
		constexpr std::uint64_t maxFogDensityGridSamples = 1'048'576;
		using CellKey = std::tuple<int, int, int>;
		bool AlignedPath(std::string_view path) { return path.substr(0, 17) == "sapphire:aligned:"; }
		bool BlendPath(std::string_view path) { return path.substr(0, 15) == "sapphire:blend:"; }
		std::string TextureKey(bool srgb, bool mipmaps, bool blended, bool singleChannel, std::string_view path) { return std::string(srgb ? "color:" : "data:") + (mipmaps ? "mips:" : "single:") + (blended ? "blended:" : "masked:") + (singleChannel ? "r8:" : "rgba8:") + std::string(path); }

		template <typename Pass, auto End>
		struct PassOwner {
			Pass* pass;
			explicit PassOwner(Pass* pass) : pass(pass) {}
			PassOwner(const PassOwner&) = delete;
			PassOwner& operator=(const PassOwner&) = delete;
			~PassOwner() { if (pass) End(pass); }
		};
		using RenderPassOwner = PassOwner<SDL_GPURenderPass, SDL_EndGPURenderPass>;
		using ComputePassOwner = PassOwner<SDL_GPUComputePass, SDL_EndGPUComputePass>;

		struct GpuMesh;
		struct GpuSkeleton;


		struct DrawState {
			Mesh* mesh;
			Skeleton* skeleton = nullptr;
			Matrix4 model;
			Matrix4 normal;
			int cellX = 0;
			int cellY = 0;
			int cellZ = 0;
			Bounds bounds;
			mutable GpuMesh* gpu = nullptr;
			mutable GpuSkeleton* gpuSkeleton = nullptr;
			mutable std::uint64_t gpuGeneration = 0;
			mutable float viewDepth = 0.0f;
			mutable float depthBucket = 0.0f;
			mutable std::uint64_t visibleGeneration = 0;
			mutable bool visible = false;
			mutable Matrix4 mvp;
			mutable std::uint64_t mvpGeneration = 0;
			bool staticCaster = false;
			int probe = -2;
		};

		struct RenderItem {
			DrawState* state = nullptr;
			Uint32 firstIndex = 0, indexCount = 0, materialIndex = 0;
		};
		struct StaticBatch {
			Mesh mesh;
			CellKey cell;
			const Object* owner = nullptr;
			std::vector<const Object*> contributors;
			DrawState state;
			RenderItem draw;
		};

		struct ObjectUniforms {
			float mvp[16];
			float model[16];
			float normal[16];
			float displacementParameters[4];
			float uvTransform[4];
			float modifierTime[4];
		};

		struct FragmentUniforms {
			float lightingParameters[4];
			float baseColor[4];
			float surfaceParameters[4];
			float customData[4][4];
			float probePosition[4];
			float probeExtent[4];
			float emissive[4];
			float probeParameters[4];
			float probeIrradiance[4][4];
		};

		struct FrameUniforms {
			float cameraPosition[4];
			float modifierTime[4];
			float fogColor[4];
			float fogParameters[4];
			float fogHeightParameters[4];
			float fogVolumeParameters[4];
			float fogSliceParameters[4];
			float fogScreenParameters[4];
			float fogViewParameters[4];
			float cameraRight[4];
			float cameraUp[4];
			float cameraForward[4];
			float ambientLightDown[4];
			float ambientLightUp[4];
			float toneParameters[4];
			float lightInfo[4];
			Uint32 lightTiles[4];
		};

		struct FogDensityInputUniforms {
			float boundsMinimum[4];
			float boundsMaximum[4];
			float parameters[4];
			float grid[4];
		};

		struct FogComputeUniforms {
			FrameUniforms frame;
			Uint32 densityInputCount[4];
			FogDensityInputUniforms densityInputs[maxFogDensityInputs + 1];
			float sliceDistances[64][4];
		};

		static_assert(offsetof(FogComputeUniforms, sliceDistances) == sizeof(FrameUniforms) + 16 + sizeof(FogDensityInputUniforms) * (maxFogDensityInputs + 1));
		static_assert(sizeof(FogComputeUniforms) == offsetof(FogComputeUniforms, sliceDistances) + 64 * 4 * sizeof(float));

		struct CachedFogDensityTexture {
			SDL_GPUTexture* texture = nullptr;
			std::uint64_t revision = 0;
			const float* samples = nullptr;
			std::size_t sampleCount = 0;
			Uint32 width = 0;
			Uint32 height = 0;
			Uint32 depth = 0;
			Bounds bounds;
		};

		using MaterialTextures = std::array<std::string, 6>;

		struct GpuMaterial {
			bool valid = true;
			const MaterialTextures* source = nullptr;
			std::array<SDL_GPUTexture*, 5> textures{};
			std::size_t references = 0;
			Uint32 flags = 0;
			bool masked = false;
		};

		struct BufferTransferSlot { SDL_GPUTransferBuffer* buffer = nullptr; Uint32 capacity = 0; };

		struct GpuMeshMaterial {
			GpuMaterial* material = nullptr;
			std::shared_ptr<const Material> cachedMaterial;
			FragmentUniforms fragment{};
			float uv[4]{};
			float displacementScale = 0.0f;
			bool uniformsReady = false;
			int mode = -1;
			bool preparedMasked = false, preparedTransparent = false;
			int sortKey = 0;
			SDL_GPUShader* mainVertex = nullptr;
			SDL_GPUShader* mainFragment = nullptr;
			std::array<SDL_GPUGraphicsPipeline*, 2> mainPipelines{}, shadowPipelines{};
		};

		struct GpuMesh {
			const LightingPage* lightingPage = nullptr;
			SDL_GPUTexture* lightingTexture = nullptr;
			SDL_GPUTexture* shadowMaskTexture = nullptr;
			SDL_GPUBuffer* vertexBuffer = nullptr;
			SDL_GPUBuffer* indexBuffer = nullptr;
			SDL_GPUBuffer* instanceBuffer = nullptr;
			BufferTransferSlot instanceTransfer;
			SDL_GPUBuffer* skinBuffer = nullptr;
			std::vector<GpuMeshMaterial> materials;
			bool materialsDirty = true;
			Uint32 indexCount = 0;
			Uint32 vertexCapacity = 0;
			Uint32 indexCapacity = 0;
			Uint32 instanceCapacity = 0;
			Uint32 skinCapacity = 0;
			Uint32 uploadedInstanceCount = 0;
			const MeshInstance* instanceSource = nullptr;
			std::size_t instanceSourceCount = 0;
			std::uint64_t instanceSourceRevision = 0;
			std::uint64_t instanceGeometryRevision = 0;
			bool instanceSourceInstanced = false;
			bool geometryDirty = false;
			bool cpuGeometryDiscarded = false;
			std::uint64_t renderGeneration = 0;
		};

		struct GpuInstance {
			float position[3];
			float rotation[4];
			float scale[3];
			float customData[4];
		};
		std::vector<GpuInstance> instanceScratch;

		struct GpuSkeleton {
			SDL_GPUBuffer* poseBuffer = nullptr;
			BufferTransferSlot poseTransfer;
			Uint32 poseCapacity = 0;
			std::pair<std::uint64_t, std::uint64_t> paletteVersions{};
		};

		struct GeometryBoundsCache { MeshRevision revision; Bounds bounds{}; float radius = 0.0f; bool ready = false; };
		struct SkinBoundsCache {
			MeshRevision revision;
			const Skeleton* skeleton = nullptr;
			std::size_t boneCount = 0;
			bool pairingChecked = false, pairingValid = false, bindReady = false, poseReady = false;
			std::uint64_t bindVersion = 0, globalVersion = 0;
			std::vector<Bounds> boneBounds;
			Bounds posedBounds = EmptyBounds();
		};

		struct BufferBindings {
			SDL_GPUBuffer *vertices = nullptr, *indices = nullptr, *attributes = nullptr, *pose = nullptr;
			void Bind(SDL_GPURenderPass* pass, const DrawState& state) {
				const auto& mesh = *state.gpu;
				if (vertices != mesh.vertexBuffer) {
					const SDL_GPUBufferBinding binding{mesh.vertexBuffer, 0};
					SDL_BindGPUVertexBuffers(pass, 0, &binding, 1); vertices = mesh.vertexBuffer;
				}
				if (indices != mesh.indexBuffer) {
					const SDL_GPUBufferBinding binding{mesh.indexBuffer, 0};
					SDL_BindGPUIndexBuffer(pass, &binding, SDL_GPU_INDEXELEMENTSIZE_32BIT); indices = mesh.indexBuffer;
				}
				SDL_GPUBuffer* nextAttributes = state.skeleton ? mesh.skinBuffer : state.mesh->instanced ? mesh.instanceBuffer : nullptr;
				if (nextAttributes && attributes != nextAttributes) {
					const SDL_GPUBufferBinding binding{nextAttributes, 0};
					SDL_BindGPUVertexBuffers(pass, 1, &binding, 1); attributes = nextAttributes;
				}
				if (state.gpuSkeleton && pose != state.gpuSkeleton->poseBuffer) {
					SDL_BindGPUVertexStorageBuffers(pass, 0, &state.gpuSkeleton->poseBuffer, 1); pose = state.gpuSkeleton->poseBuffer;
				}
			}
		};

		struct PendingGpuSubmission {
			SDL_GPUFence* fence;
			Uint64 submittedAt;
		};

		SDL_GPUDevice* gpuDevice = nullptr;
		constexpr Uint32 noShadowLayer = 0xFFFFFFFFu;
		constexpr Uint32 cascadeCount = 3;
		constexpr Uint32 lightTileSize = 32;
		struct StorageBuffer {
			SDL_GPUBuffer* buffer = nullptr;
			BufferTransferSlot transfer;
			Uint32 capacity = 0;
			std::vector<std::uint8_t> contents;
		};
		StorageBuffer lightStorage, tileStorage, shadowViewStorage;
		struct ShadowViewData { float matrix[16]; float parameters[4]; Uint32 layers[4]; };
		static_assert(sizeof(ShadowViewData) == 96);
		struct ShadowCache {
			std::size_t pool = 0;
			Uint32 layer = noShadowLayer;
			Matrix4 matrix{};
			Bounds volume{};
			bool valid = false;
			std::uint64_t frame = 0;
		};
		struct ShadowPool {
			SDL_GPUTexture* texture = nullptr;
			SDL_GPUTextureFormat format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
			Uint32 resolution = 0;
			Uint32 capacity = 0;
			Uint32 limit = 0;
			std::vector<ShadowCache*> owners;
		};
		std::array<ShadowPool, 2> shadowPools;
		std::map<std::pair<const Light*, int>, ShadowCache> shadowCaches;
		std::vector<Bounds> staticShadowChanges;
		bool staticShadowReset = true;
		std::uint64_t shadowFrame = 0;
		SDL_GPUSampler* shadowSampler = nullptr;
		SDL_GPUSampler* lightmapSampler = nullptr;
		SDL_GPUSampler* reflectionSampler = nullptr;
		SDL_GPUTexture* reflectionTexture = nullptr;
		SDL_GPUTexture* emptyReflectionTexture = nullptr;
		std::vector<std::shared_ptr<const ReflectionCapture>> reflectionCaptures;
		SDL_GPUTexture* emptyShadowTexture = nullptr;
		std::vector<RayTracing::TraceLight> lightRecords;
		std::vector<ShadowViewData> shadowViews;
		std::vector<Uint32> tileData;
		struct CachedLightingPage {
			std::shared_ptr<const LightingPage> page;
			SDL_GPUTexture* irradiance = nullptr;
			SDL_GPUTexture* mask = nullptr;
			std::size_t references = 0;
		};
		std::unordered_map<const LightingPage*, CachedLightingPage> lightingPages;
		SDL_GPUTextureFormat pipelineColorFormat = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
		SDL_GPUComputePipeline* fogComputePipeline = nullptr;
		SDL_GPUGraphicsPipeline* fogBackgroundPipeline = nullptr;
		SDL_GPUSampler* fogSampler = nullptr;
		SDL_GPUTexture* fogVolumeTexture = nullptr;
		SDL_GPUTexture* emptyFogVolumeTexture = nullptr;
		std::unordered_map<const FogDensitySource*, CachedFogDensityTexture> fogDensityTextures;
		Uint32 fogGridWidth = 0;
		Uint32 fogGridHeight = 0;
		Uint32 fogGridSlices = 0;
		std::array<float, 256> fogSliceDistances{};
		float fogSliceNear = 0.0f;
		float fogSliceFar = 0.0f;
		Uint32 fogSliceDistanceCount = 0;
		bool fogDensityGridSupported = false;
		bool fogDensityLimitReported = false;
		bool fogDensityFormatReported = false;
		bool volumetricFogSupported = false;
		SDL_GPUGraphicsPipeline* colliderDebugPipeline = nullptr;
		SDL_GPUBuffer* colliderDebugBuffer = nullptr;
		Uint32 colliderDebugCapacity = 0;
		BufferTransferSlot colliderDebugTransfer;
		enum class MeshPass { Opaque, Transparent, CascadeShadow, LocalShadow };
		enum class StageKind { MainVertex, MainFragment, ShadowFragment };
		using StageKey = std::tuple<StageKind, int, bool, bool, std::string, std::string, std::string, std::string>;
		struct StageLess {
			using is_transparent = void;
			template <typename Key> static auto View(const Key& key) { return std::make_tuple(std::get<0>(key), std::get<1>(key), std::get<2>(key), std::get<3>(key), std::string_view(std::get<4>(key)), std::string_view(std::get<5>(key)), std::string_view(std::get<6>(key)), std::string_view(std::get<7>(key))); }
			template <typename A, typename B> bool operator()(const A& a, const B& b) const { return View(a) < View(b); }
		};
		using PipelineKey = std::tuple<SDL_GPUShader*, SDL_GPUShader*, int, MeshPass, bool>;
		struct PipelineLess {
			bool operator()(const PipelineKey& a, const PipelineKey& b) const {
				if (std::get<0>(a) != std::get<0>(b)) return std::less<SDL_GPUShader*>{}(std::get<0>(a), std::get<0>(b));
				if (std::get<1>(a) != std::get<1>(b)) return std::less<SDL_GPUShader*>{}(std::get<1>(a), std::get<1>(b));
				return std::tie(std::get<2>(a), std::get<3>(a), std::get<4>(a)) < std::tie(std::get<2>(b), std::get<3>(b), std::get<4>(b));
			}
		};
		std::map<StageKey, SDL_GPUShader*, StageLess> stageCache;
		std::map<PipelineKey, SDL_GPUGraphicsPipeline*, PipelineLess> pipelineCache;
		template <std::size_t Count> struct ShaderArrayOwner {
			std::array<SDL_GPUShader*, Count> shaders{};
			~ShaderArrayOwner() { for (auto* shader : shaders) if (shader) SDL_ReleaseGPUShader(gpuDevice, shader); }
		};
		SDL_GPUGraphicsPipeline* ResolvePipeline(GpuMeshMaterial& material, MeshPass pass, bool cull);

		SDL_GPUTexture* depthTexture = nullptr;
		SDL_GPUTexture* sceneDepthTexture = nullptr;
		SDL_GPUTexture* sceneColorTexture = nullptr;
		SDL_GPUTexture* sceneColorCopy = nullptr;
		int batchCellSize = -1;
		SDL_GPUTexture* whiteTexture = nullptr;
		SDL_GPUSampler* sampler = nullptr;
		int samplerAnisotropy = 0;
		Uint32 depthWidth = 0;
		Uint32 depthHeight = 0;
		float fpsElapsed = 0.0f;
		std::uint32_t fpsFrames = 0;
		std::uint64_t cullingTimeNanoseconds = 0;
		std::uint64_t renderTimeNanoseconds = 0;
		std::uint64_t drawCallCount = 0;
		std::uint64_t sceneTriangleCount = 0;
		std::uint64_t meshRebuildCount = 0;
		std::uint64_t renderGeneration = 0;
		std::uint64_t uploadedBytes = 0;
		std::uint64_t previousUploadedBytes = 0;
		std::uint64_t frameUploadedBytes = 0;
		std::size_t peakUploadBytes = 0;
		struct Allocation {
			std::uint64_t bytes;
			bool texture;
		};
		std::unordered_map<const void*, Allocation> allocations;
		std::uint64_t textureBytes = 0;
		std::uint64_t bufferBytes = 0;
		std::uint64_t peakResourceBytes = 0;
		std::array<float, 120> frameSamples{};
		std::size_t frameSampleCount = 0;
		std::size_t frameSampleIndex = 0;
		float medianFrameTime = 0.0f;
		float slowFrameTime = 0.0f;
		std::uint64_t submitTimeNanoseconds = 0;
		std::uint64_t gpuCompletionLatencyNanoseconds = 0;
		bool hasGpuCompletionLatency = false;
		std::string fpsString = "0";
		std::string triangleCountString = "0/0";
		std::unordered_map<Mesh*, GpuMesh> gpuMeshes;
		std::unordered_map<Skeleton*, GpuSkeleton> gpuSkeletons;
		std::map<MaterialTextures, GpuMaterial> gpuMaterials;
		std::unordered_map<Mesh*, Bounds> meshBounds;
		std::unordered_map<Mesh*, GeometryBoundsCache> geometryBounds;
		std::unordered_map<Mesh*, SkinBoundsCache> skinBounds;
		struct CachedTexture { SDL_GPUTexture* texture; std::size_t references; bool masked; const std::string* key; };
		std::unordered_map<std::string, CachedTexture> textures;
		std::deque<PendingGpuSubmission> pendingGpuSubmissions;
		std::vector<std::unique_ptr<StaticBatch>> staticBatches;
		std::vector<const RenderItem*> renderItems;
		std::vector<const RenderItem*> visibleItems;
		struct MeshSource {
			Mesh* mesh = nullptr;
			PhysicsBody* body = nullptr;
			MeshRevision geometry;
			Transform observedTransform;
			std::vector<std::shared_ptr<const Material>> observedMaterials;
			std::vector<MeshSection> observedSections;
			bool observedStatic = false, observedInstanced = false, observedCull = false, observedAnimated = false, observedCast = false, dataValid = false, sectionsValid = false;
			Vector3 observedPadding;
			Skeleton* observedSkeleton = nullptr;
			bool batched = false;
			bool seen = false;
			const MeshInstance* instanceData = nullptr;
			std::size_t instanceCount = 0;
			std::uint64_t instanceRevision = 0;
			std::uint64_t instanceGeometryRevision = 0;
			std::set<CellKey> cells;
			std::vector<CellKey> triangleCells;
			std::vector<Vector3> preparedPositions, preparedNormals;
			std::vector<std::uint8_t> positionReady, normalReady;
			DrawState state;
			std::vector<RenderItem> draws;
			bool drawReady = false;
		};
		std::unordered_map<const Object*, MeshSource> meshSources;
		struct MeshEntry {
			const Object* object;
			MeshSource* source;
		};
		std::vector<MeshEntry> meshEntries;
		std::set<CellKey> dirtyCells;
		std::set<CellKey> pendingDirtyCells;

		std::unordered_map<SDL_GPUTexture*, CachedTexture*> textureEntries;
		SDL_GPUCommandBuffer* uploadCommandBuffer = nullptr;
		SDL_GPUCopyPass* uploadPass = nullptr;
		std::vector<SDL_GPUTransferBuffer*> uploadTransfers;
		std::size_t uploadBytes = 0;


		void TrackAllocation(const void* resource, std::uint64_t bytes, bool texture) {
			if (!resource) return;
			allocations.emplace(resource, Allocation{bytes, texture});
			(texture ? textureBytes : bufferBytes) += bytes;
			peakResourceBytes = std::max(peakResourceBytes, textureBytes + bufferBytes);
		}

		void ReleaseAllocation(const void* resource) {
			const auto allocation = allocations.find(resource);
			if (allocation == allocations.end()) return;
			(allocation->second.texture ? textureBytes : bufferBytes) -= allocation->second.bytes;
			allocations.erase(allocation);
		}

		SDL_GPUTexture* CreateTextureResource(SDL_GPUDevice* device, const SDL_GPUTextureCreateInfo& info) {
			SDL_GPUTexture* texture = SDL_CreateGPUTexture(device, &info);
			if (!texture) {
				SDL_Log("Create GPU texture: %s", SDL_GetError());
				return nullptr;
			}
			std::uint64_t bytes = 0;
			for (Uint32 level = 0; level < info.num_levels; ++level) {
				const Uint32 layers = info.type == SDL_GPU_TEXTURETYPE_3D ? std::max(1u, info.layer_count_or_depth >> level) : info.layer_count_or_depth;
				bytes += static_cast<std::uint64_t>(SDL_CalculateGPUTextureFormatSize(info.format, std::max(1u, info.width >> level), std::max(1u, info.height >> level), 1)) * layers;
			}
			TrackAllocation(texture, bytes * (1u << info.sample_count), true);
			return texture;
		}

		struct TransferBufferOwner {
			SDL_GPUDevice* device;
			SDL_GPUTransferBuffer* buffer;
			~TransferBufferOwner() { if (buffer) ReleaseTransferBuffer(device, buffer); }
			void RetainForUpload() {
				uploadTransfers.push_back(buffer);
				buffer = nullptr;
			}
		};

		bool CopyBufferUpload(SDL_GPUDevice* device, SDL_GPUCopyPass* pass, SDL_GPUBuffer* buffer, const void* data, Uint32 size, bool cycle, BufferTransferSlot* retained = nullptr) {
			if (!pass || !buffer) return false;
			TransferBufferOwner temporary{device, nullptr};
			SDL_GPUTransferBuffer* transfer;
			if (retained) {
				if (!retained->buffer || retained->capacity < size) {
					auto* next = CreateTransferBuffer(device, size);
					if (!next) return false;
					if (retained->buffer) ReleaseTransferBuffer(device, retained->buffer);
					retained->buffer = next;
					retained->capacity = size;
				}
				transfer = retained->buffer;
			}
			else { temporary.buffer = CreateTransferBuffer(device, size); transfer = temporary.buffer; }
			void* mapped = transfer ? SDL_MapGPUTransferBuffer(device, transfer, retained != nullptr) : nullptr;
			if (!mapped) {
				SDL_Log("Map buffer transfer: %s", SDL_GetError());
				return false;
			}
			std::memcpy(mapped, data, size);
			SDL_UnmapGPUTransferBuffer(device, transfer);
			SDL_GPUTransferBufferLocation source{transfer, 0};
			SDL_GPUBufferRegion destination{buffer, 0, size};
			SDL_UploadToGPUBuffer(pass, &source, &destination, cycle);
			if (!retained) temporary.RetainForUpload();
			return true;
		}

		void ReleaseUploadTransfers() {
			for (auto* transfer : uploadTransfers) ReleaseTransferBuffer(gpuDevice, transfer);
			uploadTransfers.clear();
		}

		void BeginUploadAccounting(Uint32 size) {
			if (uploadBytes + size > 32 * 1024 * 1024) FlushUploads();
			uploadBytes += size;
			RecordUpload(size);
			peakUploadBytes = std::max(peakUploadBytes, uploadBytes);
		}

		bool ValidFogGridDimensions(Uint32 width, Uint32 height, Uint32 depth, std::size_t sampleSize) {
			if (!width || !height || !depth) return false;
			std::uint64_t samples = width;
			if (samples > maxFogDensityGridSamples || height > maxFogDensityGridSamples / samples) return false;
			samples *= height;
			if (depth > maxFogDensityGridSamples / samples) return false;
			samples *= depth;
			return samples == sampleSize;
		}

		SDL_GPUCopyPass* BeginUploads() {
			if (!uploadCommandBuffer) uploadCommandBuffer = SDL_AcquireGPUCommandBuffer(gpuDevice);
			if (uploadCommandBuffer && !uploadPass) uploadPass = SDL_BeginGPUCopyPass(uploadCommandBuffer);
			if (!uploadPass) SDL_Log("Begin upload copy pass: %s", SDL_GetError());
			return uploadPass;
		}

		SDL_GPUTexture* UploadFogDensityGrid(const FogDensityInput& input) {
			if (!fogDensityGridSupported || !ValidFogGridDimensions(input.width, input.heightSamples, input.depth, input.samples.size())) return nullptr;
			const std::uint64_t sampleCount = input.samples.size();
			const std::uint64_t byteCount = sampleCount * sizeof(float);
			SDL_GPUTextureCreateInfo textureInfo{};
			textureInfo.type = SDL_GPU_TEXTURETYPE_3D;
			textureInfo.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
			textureInfo.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
			textureInfo.width = input.width;
			textureInfo.height = input.heightSamples;
			textureInfo.layer_count_or_depth = input.depth;
			textureInfo.num_levels = 1;
			textureInfo.sample_count = SDL_GPU_SAMPLECOUNT_1;
			SDL_GPUTexture* texture = CreateTextureResource(gpuDevice, textureInfo);
			if (!texture) return nullptr;
			BeginUploadAccounting(static_cast<Uint32>(byteCount));
			TransferBufferOwner transfer{gpuDevice, CreateTransferBuffer(gpuDevice, static_cast<Uint32>(byteCount))};
			void* mapped = transfer.buffer ? SDL_MapGPUTransferBuffer(gpuDevice, transfer.buffer, false) : nullptr;
			SDL_GPUCopyPass* pass = mapped ? BeginUploads() : nullptr;
			if (!pass) {
				if (mapped) SDL_UnmapGPUTransferBuffer(gpuDevice, transfer.buffer);
				ReleaseTexture(gpuDevice, texture);
				return nullptr;
			}
			std::memcpy(mapped, input.samples.data(), static_cast<std::size_t>(byteCount));
			SDL_UnmapGPUTransferBuffer(gpuDevice, transfer.buffer);
			SDL_GPUTextureTransferInfo source{};
			source.transfer_buffer = transfer.buffer;
			source.pixels_per_row = input.width;
			source.rows_per_layer = input.heightSamples;
			SDL_GPUTextureRegion destination{};
			destination.texture = texture;
			destination.w = input.width;
			destination.h = input.heightSamples;
			destination.d = input.depth;
			SDL_UploadToGPUTexture(pass, &source, &destination, false);
			transfer.RetainForUpload();
			return texture;
		}

		bool ValidFogDensityBounds(const Bounds& bounds) {
			return std::isfinite(bounds.minimum.x) && std::isfinite(bounds.minimum.y) && std::isfinite(bounds.minimum.z) &&
			std::isfinite(bounds.maximum.x) && std::isfinite(bounds.maximum.y) && std::isfinite(bounds.maximum.z) &&
			bounds.maximum.x > bounds.minimum.x && bounds.maximum.y > bounds.minimum.y && bounds.maximum.z > bounds.minimum.z;
		}

		bool SameFogDensityBounds(const Bounds& first, const Bounds& second) {
			return first.minimum.x == second.minimum.x && first.minimum.y == second.minimum.y && first.minimum.z == second.minimum.z &&
			first.maximum.x == second.maximum.x && first.maximum.y == second.maximum.y && first.maximum.z == second.maximum.z;
		}

		bool ValidFogDensityInput(const FogDensityInput& input) {
			if (input.encoding == FogDensityInput::Encoding::ExponentialHeight) {
				return std::isfinite(input.density) && input.density >= 0.0f && std::isfinite(input.height) &&
				std::isfinite(input.falloff) && input.falloff >= 0.0f && std::isfinite(input.endDistance) && input.endDistance > 0.0f;
			}
			if (input.encoding != FogDensityInput::Encoding::SampledGrid || !ValidFogDensityBounds(input.bounds) || !input.width || !input.heightSamples || !input.depth) return false;
			return ValidFogGridDimensions(input.width, input.heightSamples, input.depth, input.samples.size());
		}

		SDL_GPUTexture* GetFogDensityTexture(const FogDensitySource* source, const FogDensityInput& input) {
			auto cached = fogDensityTextures.find(source);
			if (cached != fogDensityTextures.end() && cached->second.revision == input.revision && cached->second.samples == input.samples.data() && cached->second.sampleCount == input.samples.size() && cached->second.width == input.width && cached->second.height == input.heightSamples && cached->second.depth == input.depth && SameFogDensityBounds(cached->second.bounds, input.bounds)) return cached->second.texture;
			if (!fogDensityGridSupported) {
				if (!fogDensityFormatReported) SDL_Log("Sampled fog density inputs unavailable: R32_FLOAT 3D textures are unsupported");
				fogDensityFormatReported = true;
				return nullptr;
			}
			for (const float density : input.samples) if (!std::isfinite(density) || density < 0.0f) return nullptr;
			SDL_GPUTexture* texture = UploadFogDensityGrid(input);
			if (!texture) return nullptr;
			if (cached != fogDensityTextures.end()) {
				if (cached->second.texture) ReleaseTexture(gpuDevice, cached->second.texture);
				cached->second = {texture, input.revision, input.samples.data(), input.samples.size(), input.width, input.heightSamples, input.depth, input.bounds};
			}
			else fogDensityTextures.emplace(source, CachedFogDensityTexture{texture, input.revision, input.samples.data(), input.samples.size(), input.width, input.heightSamples, input.depth, input.bounds});
			return texture;
		}

		bool IsBatchable(const Material& material) { return !material.transparent && material.displacementTexturePath.empty() && material.vertexModifierSource.empty() && material.fragmentNormalSource.empty() && material.depthSurfaceSource.empty(); }

		bool IsBatchable(const Mesh& mesh) {
			if (mesh.IsSkinned()) return false;
			if (mesh.materials.empty()) return IsBatchable(mesh.material);
			for (const auto& material : mesh.materials) if (!IsBatchable(material)) return false;
			return true;
		}

		bool SameSections(const std::vector<MeshSection>& a, const std::vector<MeshSection>& b) {
			if (a.size() != b.size()) return false;
			for (std::size_t index = 0; index < a.size(); ++index) if (std::tie(a[index].firstIndex, a[index].indexCount, a[index].materialIndex) != std::tie(b[index].firstIndex, b[index].indexCount, b[index].materialIndex)) return false;
			return true;
		}

		Bounds ExpandBounds(const Mesh& mesh, Bounds bounds) {
			bounds.minimum = Subtract(bounds.minimum, mesh.vertexBoundsPadding);
			bounds.maximum = Add(bounds.maximum, mesh.vertexBoundsPadding);
			float displacement = 0.0f;
			for (std::size_t index = 0; index < mesh.MaterialCount(); ++index) if (!mesh.GetMaterial(index).displacementTexturePath.empty()) displacement = std::max(displacement, std::abs(mesh.GetMaterial(index).displacementScale));
			bounds.minimum = Subtract(bounds.minimum, {displacement, displacement, displacement});
			bounds.maximum = Add(bounds.maximum, {displacement, displacement, displacement});
			return bounds;
		}

		std::string Milliseconds(double value) {
			std::ostringstream stream;
			stream << std::fixed << std::setprecision(2) << value << " ms";
			return stream.str();
		}

		void UpdateGpuCompletionLatency() {
			while (!pendingGpuSubmissions.empty()) {
				auto& submission = pendingGpuSubmissions.front();
				if (!SDL_QueryGPUFence(gpuDevice, submission.fence)) return;
				gpuCompletionLatencyNanoseconds = SDL_GetTicksNS() - submission.submittedAt;
				hasGpuCompletionLatency = true;
				SDL_ReleaseGPUFence(gpuDevice, submission.fence);
				pendingGpuSubmissions.pop_front();
			}
		}


		Transform CameraWorldTransform(const Camera& camera) {
			Transform transform = camera.owner->transform;
			TransformAccess::SetScale(transform, {1.0f, 1.0f, 1.0f});
			return transform;
		}

		Matrix4 PerspectiveFromTangent(float tanHalfFov, float aspectRatio, float nearClip, float farClip) {
			const float scale = 1.0f / tanHalfFov;
			Matrix4 matrix{};
			matrix.values[0] = scale / aspectRatio;
			matrix.values[5] = scale;
			matrix.values[10] = farClip / (farClip - nearClip);
			matrix.values[11] = 1.0f;
			matrix.values[14] = -(nearClip * farClip) / (farClip - nearClip);
			return matrix;
		}

		Matrix4 Perspective(float fieldOfView, float aspectRatio, float nearClip, float farClip) { return PerspectiveFromTangent(std::tan(fieldOfView * Math::degreesToRadians * 0.5f), aspectRatio, nearClip, farClip); }
		Matrix4 ViewAxes(const Vector3& position, const Vector3& right, const Vector3& up, const Vector3& forward) {
			Matrix4 matrix = Identity();
			matrix.values[0] = right.x; matrix.values[4] = right.y; matrix.values[8] = right.z; matrix.values[12] = -Dot(right, position);
			matrix.values[1] = up.x; matrix.values[5] = up.y; matrix.values[9] = up.z; matrix.values[13] = -Dot(up, position);
			matrix.values[2] = forward.x; matrix.values[6] = forward.y; matrix.values[10] = forward.z; matrix.values[14] = -Dot(forward, position);
			return matrix;
		}

		Matrix4 ViewDirection(const Vector3& position, const Vector3& direction, const Vector3& upDirection) {
			const Vector3 forward = Normalize(direction);
			const Vector3 right = Normalize(Cross(upDirection, forward));
			const Vector3 up = Cross(forward, right);
			return ViewAxes(position, right, up, forward);
		}

		namespace Culling {
			struct PlaneSet {
				Vector3 normals[6];
				float offsets[6]{};
				int count = 0;
				void Append(const Vector3& normal, float offset) {
					if (count >= 6) return;
					normals[count] = normal;
					offsets[count++] = offset;
				}
				bool Overlaps(const Bounds& bounds) const {
					const Vector3 center = Scale(Add(bounds.minimum, bounds.maximum), 0.5f);
					const Vector3 extent = Scale(Subtract(bounds.maximum, bounds.minimum), 0.5f);
					for (int index = 0; index < count; ++index) {
						const Vector3& normal = normals[index];
						if (Dot(normal, center) + offsets[index] + std::abs(normal.x) * extent.x + std::abs(normal.y) * extent.y + std::abs(normal.z) * extent.z < 0.0f) return false;
					}
					return true;
				}
			};

			struct Frustum {
				Vector3 position;
				Vector3 right;
				Vector3 up;
				Vector3 forward;
				float tanHalfFov;
				float aspectRatio;
				float farClip;
				PlaneSet planes;
				Matrix4 view;
			};

			struct Basic {
				float behindCameraDistance = 1.0f;
				float fovPadding = 1.05f;
			};
			constexpr Basic basic{};

			void PrepareFrustum(Frustum& frustum) {
				const float height = frustum.tanHalfFov * basic.fovPadding;
				const float width = height * frustum.aspectRatio;
				const Vector3 normals[6] = {Add(frustum.right, Scale(frustum.forward, width)), Add(Scale(frustum.right, -1.0f), Scale(frustum.forward, width)), Add(frustum.up, Scale(frustum.forward, height)), Add(Scale(frustum.up, -1.0f), Scale(frustum.forward, height)), Scale(frustum.forward, -1.0f), frustum.forward};
				const float offsets[6] = {0.0f, 0.0f, 0.0f, 0.0f, frustum.farClip, basic.behindCameraDistance};
				frustum.planes = {};
				for (int index = 0; index < 6; ++index) frustum.planes.Append(normals[index], offsets[index] - Dot(normals[index], frustum.position));
			}

			Frustum FromCamera(const Camera& camera, const Transform& transform, float aspectRatio) {
				Vector3 axes[3];
				GetAxes(transform, axes);
				Frustum frustum{
					transform.position,
					Scale(axes[0], -1.0f),
					axes[2],
					Scale(axes[1], -1.0f),
					std::tan(camera.fieldOfView * Math::degreesToRadians * 0.5f),
					aspectRatio,
					camera.far
				};
				PrepareFrustum(frustum);
				frustum.view = ViewDirection(frustum.position, frustum.forward, frustum.up);
				return frustum;
			}

			const Bounds& GetBounds(Mesh* mesh) {
				auto& geometry = geometryBounds[mesh];
				if (!geometry.ready || !geometry.revision.Matches(*mesh)) {
					Bounds bounds{};
					float maximumRadiusSquared = 0.0f;
					if (!mesh->data.vertices.empty()) {
						bounds = {mesh->data.vertices.front().position, mesh->data.vertices.front().position};
						for (const auto& vertex : mesh->data.vertices) {
							Include(bounds, vertex.position);
							maximumRadiusSquared = std::max(maximumRadiusSquared, Dot(vertex.position, vertex.position));
						}
					}
					geometry.bounds = bounds; geometry.radius = std::sqrt(maximumRadiusSquared);
					geometry.revision.Set(*mesh); geometry.ready = true;
					meshBounds.erase(mesh);
				}
				auto [entry, inserted] = meshBounds.try_emplace(mesh);
				if (inserted) {
					Bounds bounds = geometry.bounds;
					if (mesh->instanced && !mesh->data.vertices.empty()) {
						bool first = true;
						for (const auto& instance : mesh->instances) {
							const float extent = geometry.radius * std::max({std::abs(instance.scale.x), std::abs(instance.scale.y), std::abs(instance.scale.z)});
							const Vector3 minimum = Subtract(instance.position, {extent, extent, extent}), maximum = Add(instance.position, {extent, extent, extent});
							if (first) { bounds = {minimum, maximum}; first = false; }
							else { Include(bounds, minimum); Include(bounds, maximum); }
						}
					}
					entry->second = mesh->data.vertices.empty() ? bounds : ExpandBounds(*mesh, bounds);
				}
				return entry->second;
			}

			bool IsVisible(const Bounds& bounds, const Frustum& frustum) { return frustum.planes.Overlaps(bounds); }
		}

		GpuMaterial* AcquireMaterial(const Material& material) {
			const auto& paths = materialTexturePaths;
			MaterialTextures key;
			for (std::size_t index = 0; index < paths.size(); ++index) key[index] = material.*paths[index];
			key[0] = Detail::OpacityTexture(material);
			key[5] = material.transparent ? "blended" : "masked";
			auto [entry, inserted] = gpuMaterials.try_emplace(std::move(key));
			auto& gpu = entry->second;
			if (inserted) {
				gpu.source = &entry->first;
				for (std::size_t index = 0; index < gpu.textures.size(); ++index) {
					const bool blendedSurface = index == 2 && (BlendPath(entry->first[index]) || AlignedPath(entry->first[index]));
					SDL_GPUTexture* texture = entry->first[index].empty() ? nullptr : LoadTexture(entry->first[index], index == 0, index < 3, index == 0 && material.transparent, index >= 3 && !AlignedPath(material.baseTexturePath));
					gpu.textures[index] = texture ? texture : whiteTexture;
					if (!texture && AlignedPath(material.baseTexturePath)) gpu.valid = false;
					if (texture && index > 0 && index < 4) gpu.flags |= index == 3 ? 8u : 1u << (index - 1);
					if (texture && blendedSurface) gpu.flags |= 64u;
				}
				const auto opacity = textureEntries.find(gpu.textures[0]);
				gpu.masked = opacity != textureEntries.end() && opacity->second->masked;
			}
			++gpu.references;
			return &gpu;
		}

		void ReleaseMaterial(GpuMaterial* material) {
			if (!material || --material->references) return;
			for (auto* texture : material->textures) if (texture != whiteTexture) ReleaseTexture(gpuDevice, texture);
			gpuMaterials.erase(*material->source);
		}

		void ReleaseLightingPage(GpuMesh& gpuMesh) {
			const auto found = lightingPages.find(gpuMesh.lightingPage);
			gpuMesh.lightingPage = nullptr;
			gpuMesh.lightingTexture = nullptr;
			gpuMesh.shadowMaskTexture = nullptr;
			if (found == lightingPages.end() || --found->second.references) return;
			ReleaseTexture(gpuDevice, found->second.irradiance);
			ReleaseTexture(gpuDevice, found->second.mask);
			lightingPages.erase(found);
		}

		void AcquireLightingPage(GpuMesh& gpuMesh, const std::shared_ptr<const BakedLighting>& bake) {
			const LightingPage* page = bake && bake->page ? bake->page.get() : nullptr;
			if (page == gpuMesh.lightingPage) return;
			ReleaseLightingPage(gpuMesh);
			if (!page || page->resolution <= 0) return;
			const auto texels = static_cast<std::size_t>(page->resolution) * page->resolution;
			if (page->irradiance.size() != texels || page->shadowMask.size() != texels) return;
			auto entry = lightingPages.find(page);
			if (entry == lightingPages.end()) {
				CachedLightingPage cached{bake->page};
				cached.irradiance = UploadTexture(gpuDevice, page->resolution, page->resolution, page->irradiance.data(), SDL_GPU_TEXTUREFORMAT_R11G11B10_UFLOAT, 4);
				cached.mask = UploadTexture(gpuDevice, page->resolution, page->resolution, page->shadowMask.data(), SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 4);
				if (!cached.irradiance || !cached.mask) {
					ReleaseTexture(gpuDevice, cached.irradiance);
					ReleaseTexture(gpuDevice, cached.mask);
					return;
				}
				entry = lightingPages.emplace(page, std::move(cached)).first;
			}
			++entry->second.references;
			gpuMesh.lightingPage = page;
			gpuMesh.lightingTexture = entry->second.irradiance;
			gpuMesh.shadowMaskTexture = entry->second.mask;
		}

		GpuMesh& GetMesh(Mesh* mesh, std::uint64_t generation = 0);

		SkinBoundsCache* ValidateSkinPairing(Mesh* mesh, Skeleton* skeleton) {
			if (mesh->instanced || !skeleton) return nullptr;
			auto& cache = skinBounds[mesh];
			if (!cache.pairingChecked || !cache.revision.Matches(*mesh) || cache.skeleton != skeleton || cache.boneCount != skeleton->bones.size()) {
				cache.revision.Set(*mesh); cache.skeleton = skeleton; cache.boneCount = skeleton->bones.size();
				cache.pairingChecked = true; cache.bindReady = false; cache.poseReady = false;
				cache.pairingValid = Detail::ValidateSkeletonIndices(mesh->data, *skeleton);
			}
			return cache.pairingValid ? &cache : nullptr;
		}

		const Bounds& GetSkinnedBounds(Mesh* mesh, Skeleton* skeleton) {
			static const Bounds empty{};
			auto* pairing = ValidateSkinPairing(mesh, skeleton);
			if (!pairing) return empty;
			auto& cache = *pairing;
			const auto& inverseBind = skeleton->InverseBindMatrices();
			const auto bindVersion = Detail::SkeletonAccess::BindVersion(*skeleton);
			if (!cache.bindReady || cache.bindVersion != bindVersion) {
				cache.boneBounds.assign(skeleton->bones.size(), EmptyBounds());
				for (std::size_t vertexIndex = 0; vertexIndex < mesh->data.vertices.size(); ++vertexIndex) {
					const auto& vertex = mesh->data.vertices[vertexIndex];
					const auto& skin = mesh->data.skinWeights[vertexIndex];
					for (int influence = 0; influence < 4; ++influence) if (skin.weights[influence]) Include(cache.boneBounds[skin.boneIndices[influence]], TransformPoint(inverseBind[skin.boneIndices[influence]], vertex.position));
				}
				cache.bindVersion = bindVersion; cache.bindReady = true; cache.poseReady = false;
			}
			const auto& globals = skeleton->PoseGlobalMatrices();
			const auto globalVersion = Detail::SkeletonAccess::GlobalVersion(*skeleton);
			if (!cache.poseReady || cache.globalVersion != globalVersion) {
				cache.posedBounds = EmptyBounds();
				for (std::size_t index = 0; index < cache.boneBounds.size(); ++index) {
					const auto& bounds = cache.boneBounds[index];
					if (bounds.minimum.x > bounds.maximum.x) continue;
					const Bounds posed = TransformBounds(bounds, globals[index]);
					Include(cache.posedBounds, posed.minimum); Include(cache.posedBounds, posed.maximum);
				}
				cache.globalVersion = globalVersion; cache.poseReady = true;
			}
			return cache.posedBounds;
		}

		DrawState PrepareDraw(Mesh* mesh, const Transform& transform, const CellKey& cell) {
			Vector3 axes[3];
			GetAxes(transform, axes);
			DrawState item{};
			item.mesh = mesh;
			item.skeleton = mesh->IsSkinned() && mesh->owner ? mesh->owner->GetComponent<Skeleton>() : nullptr;
			item.model = Model(transform, axes);
			item.normal = NormalMatrix(transform, axes);
			item.cellX = std::get<0>(cell);
			item.cellY = std::get<1>(cell);
			item.cellZ = std::get<2>(cell);
			Bounds localBounds = item.skeleton ? GetSkinnedBounds(mesh, item.skeleton) : Culling::GetBounds(mesh);
			if (item.skeleton) localBounds = ExpandBounds(*mesh, localBounds);
			item.bounds = TransformBounds(localBounds, item.model);
			const auto gpu = gpuMeshes.find(mesh);
			item.gpu = gpu == gpuMeshes.end() ? nullptr : &gpu->second;
			return item;
		}

		void SetDrawSection(RenderItem& item, const MeshSection& section) {
			item.firstIndex = section.firstIndex;
			item.indexCount = section.indexCount;
			item.materialIndex = section.materialIndex;
		}

		void ReleaseMesh(Mesh* mesh, bool geometryOnly = false) {
			meshBounds.erase(mesh);
			geometryBounds.erase(mesh);
			skinBounds.erase(mesh);
			const auto entry = gpuMeshes.find(mesh);
			if (entry == gpuMeshes.end()) return;
			auto& gpuMesh = entry->second;
			if (geometryOnly) {
				gpuMesh.geometryDirty = true;
				if (!gpuMesh.cpuGeometryDiscarded && (mesh->data.vertices.empty() || mesh->data.indices.empty())) gpuMesh.indexCount = 0;
				return;
			}
			ReleaseBuffer(gpuDevice, gpuMesh.vertexBuffer);
			ReleaseBuffer(gpuDevice, gpuMesh.indexBuffer);
			ReleaseBuffer(gpuDevice, gpuMesh.instanceBuffer);
			if (gpuMesh.instanceTransfer.buffer) ReleaseTransferBuffer(gpuDevice, gpuMesh.instanceTransfer.buffer);
			ReleaseBuffer(gpuDevice, gpuMesh.skinBuffer);
			gpuMesh.vertexBuffer = nullptr;
			gpuMesh.indexBuffer = nullptr;
			gpuMesh.skinBuffer = nullptr;
			gpuMesh.indexCount = 0;
			for (auto& material : gpuMesh.materials) ReleaseMaterial(material.material);
			ReleaseLightingPage(gpuMesh);
			gpuMeshes.erase(entry);
		}


		int FindCapture(const Vector3& point) {
			int found = -1, nearest = -1;
			float smallest = std::numeric_limits<float>::max(), closest = std::numeric_limits<float>::max();
			for (std::size_t index = 0; index < reflectionCaptures.size(); ++index) {
				const auto& capture = *reflectionCaptures[index];
				const Vector3 outside{std::max(std::abs(point.x - capture.center.x) - capture.extent.x, 0.0f), std::max(std::abs(point.y - capture.center.y) - capture.extent.y, 0.0f), std::max(std::abs(point.z - capture.center.z) - capture.extent.z, 0.0f)};
				const float distance = Length(outside);
				if (distance < closest) {
					closest = distance;
					nearest = static_cast<int>(index);
				}
				if (distance > 0.0f) continue;
				const float volume = capture.extent.x * capture.extent.y * capture.extent.z;
				if (volume < smallest) {
					smallest = volume;
					found = static_cast<int>(index);
				}
			}
			return found >= 0 ? found : nearest;
		}

		const Vector3& SourcePosition(MeshSource& source, const Matrix4& model, std::uint32_t index) {
			if (!source.positionReady[index]) {
				source.preparedPositions[index] = TransformPoint(model, source.mesh->data.vertices[index].position);
				source.positionReady[index] = 1;
			}
			return source.preparedPositions[index];
		}

		void PrepareSourceCells(MeshSource& source, const Object& object, int cellSize) {
			const auto& data = source.mesh->data;
			source.preparedPositions.resize(data.vertices.size());
			source.positionReady.assign(data.vertices.size(), 0);
			source.triangleCells.clear();
			source.cells.clear();
			if (data.indices.empty()) return;
			if (cellSize <= 0) { source.cells.insert(CellKey{}); return; }
			const Matrix4 model = Model(object.transform);
			source.triangleCells.reserve(data.indices.size() / 3);
			for (std::size_t index = 0; index + 2 < data.indices.size(); index += 3) {
				const CellKey cell = TriangleCell(SourcePosition(source, model, data.indices[index]), SourcePosition(source, model, data.indices[index + 1]), SourcePosition(source, model, data.indices[index + 2]), cellSize);
				source.triangleCells.push_back(cell);
				source.cells.insert(cell);
			}
		}

		void BuildStaticBatches(Scene& scene, bool rebuildAll) {
			++meshRebuildCount;
			std::vector<GpuMaterial*> retainedMaterials;
			struct RetainedMaterials {
				std::vector<GpuMaterial*>& materials;
				~RetainedMaterials() { for (auto* material : materials) ReleaseMaterial(material); }
			} retained{retainedMaterials};
			std::size_t destination = 0;
			for (std::size_t index = 0; index < staticBatches.size(); ++index) {
				auto& batch = staticBatches[index];
				if (rebuildAll || dirtyCells.count(batch->cell)) {
					staticShadowChanges.push_back(batch->state.bounds);
					const auto gpu = gpuMeshes.find(&batch->mesh);
					if (gpu != gpuMeshes.end()) for (auto& material : gpu->second.materials) if (material.material) {
						retainedMaterials.push_back(material.material);
						++material.material->references;
					}
					ReleaseMesh(&batch->mesh);
				}
				else {
					if (destination != index) staticBatches[destination] = std::move(batch);
					++destination;
				}
			}
			staticBatches.resize(destination);

			using GroupKey = std::tuple<Material, bool, bool, bool, const LightingPage*>;
			using BatchKey = std::tuple<int, int, int, std::size_t, int>;
			std::map<GroupKey, std::size_t> groups;
			std::vector<GroupKey> groupData;
			std::vector<std::shared_ptr<const BakedLighting>> groupLighting;
			struct BatchData { MeshData mesh; const Object* owner; Bounds bounds = EmptyBounds(); std::vector<const Object*> contributors; };
			std::map<BatchKey, BatchData> batchData;
			for (const auto& meshEntry : meshEntries) {
				auto& source = *meshEntry.source;
				if (!source.batched) continue;
				Mesh* mesh = source.mesh;
				const auto* object = meshEntry.object;
				if (mesh->data.vertices.empty() || mesh->data.indices.empty()) continue;
				if (!rebuildAll && std::none_of(source.cells.begin(), source.cells.end(), [&](const CellKey& cell) { return dirtyCells.count(cell); })) continue;
				if (rebuildAll || (scene.cellSize > 0 && source.triangleCells.size() != mesh->data.indices.size() / 3) || source.positionReady.size() != mesh->data.vertices.size()) PrepareSourceCells(source, *object, scene.cellSize);
				Vector3 axes[3];
				GetAxes(object->transform, axes);
				const Matrix4 model = Model(object->transform, axes), normal = NormalMatrix(object->transform, axes);
				const auto& padding = mesh->vertexBoundsPadding;
				const Vector3 worldPadding{
					std::abs(model.values[0]) * padding.x + std::abs(model.values[4]) * padding.y + std::abs(model.values[8]) * padding.z,
					std::abs(model.values[1]) * padding.x + std::abs(model.values[5]) * padding.y + std::abs(model.values[9]) * padding.z,
					std::abs(model.values[2]) * padding.x + std::abs(model.values[6]) * padding.y + std::abs(model.values[10]) * padding.z};
				source.preparedNormals.resize(mesh->data.vertices.size());
				source.normalReady.assign(mesh->data.vertices.size(), 0);
				std::map<BatchKey, std::unordered_map<std::uint32_t, std::uint32_t>> vertexMaps;
				for (std::size_t sectionIndex = 0; sectionIndex < mesh->SectionCount(); ++sectionIndex) {
					const auto section = mesh->GetSection(sectionIndex);
					std::size_t sectionGroup = std::numeric_limits<std::size_t>::max();
					for (std::size_t index = section.firstIndex; index + 2 < static_cast<std::size_t>(section.firstIndex) + section.indexCount; index += 3) {
						const CellKey cell = scene.cellSize > 0 ? source.triangleCells[index / 3] : CellKey{};
						if (!rebuildAll && !dirtyCells.count(cell)) continue;
						if (sectionGroup == std::numeric_limits<std::size_t>::max()) {
							const GroupKey group{mesh->GetMaterial(section.materialIndex), mesh->cullBackfaces, mesh->vertexAnimated, mesh->castShadows, mesh->bakedLighting ? mesh->bakedLighting->page.get() : nullptr};
							const auto [entry, inserted] = groups.try_emplace(group, groupData.size());
							if (inserted) {
								groupData.push_back(group);
								groupLighting.push_back(mesh->bakedLighting);
							}
							sectionGroup = entry->second;
						}
						const auto [x, y, z] = cell;
						const Vector3 centroid = Scale(Add(Add(SourcePosition(source, model, mesh->data.indices[index]), SourcePosition(source, model, mesh->data.indices[index + 1])), SourcePosition(source, model, mesh->data.indices[index + 2])), 1.0f / 3.0f);
						const BatchKey key{x, y, z, sectionGroup, FindCapture(centroid)};
						auto [batchEntry, insertedBatch] = batchData.try_emplace(key, BatchData{{}, object});
						if (!insertedBatch && batchEntry->second.owner != object) batchEntry->second.owner = nullptr;
						if (batchEntry->second.contributors.empty() || batchEntry->second.contributors.back() != object) batchEntry->second.contributors.push_back(object);
						auto& output = batchEntry->second.mesh;
						auto& vertexMap = vertexMaps[key];
						for (int corner = 0; corner < 3; ++corner) {
							const auto sourceIndex = mesh->data.indices[index + corner];
							auto [entry, inserted] = vertexMap.try_emplace(sourceIndex, static_cast<std::uint32_t>(output.vertices.size()));
							if (inserted) {
								MeshVertex vertex = mesh->data.vertices[sourceIndex];
								vertex.position = SourcePosition(source, model, sourceIndex);
								if (!source.normalReady[sourceIndex]) {
									source.preparedNormals[sourceIndex] = TransformNormal(normal, vertex.normal);
									source.normalReady[sourceIndex] = 1;
								}
								vertex.normal = source.preparedNormals[sourceIndex];
								Include(batchEntry->second.bounds, Subtract(vertex.position, worldPadding));
								Include(batchEntry->second.bounds, Add(vertex.position, worldPadding));
								output.vertices.push_back(vertex);
							}
							output.indices.push_back(entry->second);
						}
					}
				}
			}
			staticBatches.reserve(staticBatches.size() + batchData.size());
			for (auto& [key, output] : batchData) {
				auto batch = std::make_unique<StaticBatch>();
				batch->mesh.data = std::move(output.mesh);
				batch->mesh.sections.push_back({0, static_cast<std::uint32_t>(batch->mesh.data.indices.size()), 0});
				const auto& group = groupData[std::get<3>(key)];
				batch->mesh.material = std::get<0>(group);
				batch->mesh.cullBackfaces = std::get<1>(group);
				batch->mesh.vertexAnimated = std::get<2>(group);
				batch->mesh.castShadows = std::get<3>(group);
				batch->mesh.bakedLighting = groupLighting[std::get<3>(key)];
				batch->cell = {std::get<0>(key), std::get<1>(key), std::get<2>(key)};
				batch->owner = output.owner;
				batch->contributors = std::move(output.contributors);
				batch->state.mesh = &batch->mesh;
				batch->state.model = Identity(); batch->state.normal = Identity();
				batch->state.cellX = std::get<0>(batch->cell); batch->state.cellY = std::get<1>(batch->cell); batch->state.cellZ = std::get<2>(batch->cell);
				batch->state.bounds = output.bounds;
				batch->state.staticCaster = batch->mesh.castShadows && !batch->mesh.vertexAnimated;
				batch->state.probe = std::get<4>(key);
				staticShadowChanges.push_back(output.bounds);
				batch->state.gpu = &GetMesh(&batch->mesh);
				batch->draw.state = &batch->state;
				SetDrawSection(batch->draw, batch->mesh.GetSection(0));
				batch->state.gpu->cpuGeometryDiscarded = true;
				batch->mesh.data = {};
				staticBatches.push_back(std::move(batch));
			}
		}

		SDL_GPUBuffer* UploadBuffer(SDL_GPUBufferUsageFlags usage, const void* data, Uint32 size, SDL_GPUBuffer* existing = nullptr, BufferTransferSlot* retained = nullptr) {
			SDL_GPUBuffer* buffer = existing ? existing : CreateBuffer(gpuDevice, usage, size);
			BeginUploadAccounting(size);
			if (CopyBufferUpload(gpuDevice, BeginUploads(), buffer, data, size, existing != nullptr, retained)) return buffer;
			if (!existing) ReleaseBuffer(gpuDevice, buffer);
			return nullptr;
		}

		void UploadMesh(const MeshData& mesh, GpuMesh& gpuMesh) {
			const auto vertexBytes = mesh.vertices.size() * sizeof(MeshVertex);
			const auto indexBytes = mesh.indices.size() * sizeof(std::uint32_t);
			const auto skinBytes = mesh.skinWeights.size() * sizeof(SkinInfluence);
			const bool replaceVertices = gpuMesh.vertexCapacity < vertexBytes;
			const bool replaceIndices = gpuMesh.indexCapacity < indexBytes;
			const bool replaceSkin = !skinBytes || gpuMesh.skinCapacity < skinBytes;
			SDL_GPUBuffer* nextVertices = UploadBuffer(SDL_GPU_BUFFERUSAGE_VERTEX, mesh.vertices.data(), static_cast<Uint32>(vertexBytes), replaceVertices ? nullptr : gpuMesh.vertexBuffer);
			SDL_GPUBuffer* nextIndices = UploadBuffer(SDL_GPU_BUFFERUSAGE_INDEX, mesh.indices.data(), static_cast<Uint32>(indexBytes), replaceIndices ? nullptr : gpuMesh.indexBuffer);
			SDL_GPUBuffer* nextSkin = skinBytes ? UploadBuffer(SDL_GPU_BUFFERUSAGE_VERTEX, mesh.skinWeights.data(), static_cast<Uint32>(skinBytes), replaceSkin ? nullptr : gpuMesh.skinBuffer) : nullptr;
			if (!nextVertices || !nextIndices || (skinBytes && !nextSkin)) {
				if (replaceVertices) ReleaseBuffer(gpuDevice, nextVertices);
				if (replaceIndices) ReleaseBuffer(gpuDevice, nextIndices);
				if (replaceSkin) ReleaseBuffer(gpuDevice, nextSkin);
				return;
			}
			if (replaceVertices) ReleaseBuffer(gpuDevice, gpuMesh.vertexBuffer);
			if (replaceIndices) ReleaseBuffer(gpuDevice, gpuMesh.indexBuffer);
			if (replaceSkin) ReleaseBuffer(gpuDevice, gpuMesh.skinBuffer);
			gpuMesh.vertexBuffer = nextVertices;
			gpuMesh.indexBuffer = nextIndices;
			gpuMesh.skinBuffer = skinBytes ? nextSkin : nullptr;
			gpuMesh.vertexCapacity = std::max(gpuMesh.vertexCapacity, static_cast<Uint32>(vertexBytes));
			gpuMesh.indexCapacity = std::max(gpuMesh.indexCapacity, static_cast<Uint32>(indexBytes));
			gpuMesh.skinCapacity = skinBytes ? std::max(gpuMesh.skinCapacity, static_cast<Uint32>(skinBytes)) : 0;
			gpuMesh.indexCount = static_cast<Uint32>(mesh.indices.size());
			gpuMesh.geometryDirty = false;
		}

		SDL_GPUTexture* CreateDepthTexture(Uint32 width, Uint32 height, bool sampleable = false) {
			SDL_GPUTextureCreateInfo textureInfo{};
			textureInfo.type = SDL_GPU_TEXTURETYPE_2D;
			textureInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
			textureInfo.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | (sampleable ? SDL_GPU_TEXTUREUSAGE_SAMPLER : 0);
			textureInfo.width = width;
			textureInfo.height = height;
			textureInfo.layer_count_or_depth = 1;
			textureInfo.num_levels = 1;
			textureInfo.sample_count = SDL_GPU_SAMPLECOUNT_1;
			return CreateTextureResource(gpuDevice, textureInfo);
		}

		SDL_GPUTexture* CreateColorTexture(Uint32 width, Uint32 height, bool target) {
			SDL_GPUTextureCreateInfo info{};
			info.type = SDL_GPU_TEXTURETYPE_2D; info.format = pipelineColorFormat; info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | (target ? SDL_GPU_TEXTUREUSAGE_COLOR_TARGET : 0);
			info.width = width; info.height = height; info.layer_count_or_depth = info.num_levels = 1; info.sample_count = SDL_GPU_SAMPLECOUNT_1;
			return CreateTextureResource(gpuDevice, info);
		}

		bool EnsureFogVolumeTexture(Uint32 width, Uint32 height, Uint32 slices) {
			if (fogVolumeTexture && width == fogGridWidth && height == fogGridHeight && slices == fogGridSlices) return true;
			SDL_GPUTextureCreateInfo textureInfo{};
			textureInfo.type = SDL_GPU_TEXTURETYPE_3D;
			textureInfo.format = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
			textureInfo.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE;
			textureInfo.width = width;
			textureInfo.height = height;
			textureInfo.layer_count_or_depth = slices;
			textureInfo.num_levels = 1;
			textureInfo.sample_count = SDL_GPU_SAMPLECOUNT_1;
			SDL_GPUTexture* nextTexture = CreateTextureResource(gpuDevice, textureInfo);
			if (!nextTexture) {
				volumetricFogSupported = false;
				return false;
			}
			if (fogVolumeTexture) ReleaseTexture(gpuDevice, fogVolumeTexture);
			fogVolumeTexture = nextTexture;
			fogGridWidth = width;
			fogGridHeight = height;
			fogGridSlices = slices;
			return true;
		}

		bool MatchesMaterial(const GpuMaterial* gpu, const Material& material) {
			if (!gpu || !gpu->source) return false;
			const auto& paths = materialTexturePaths;
			for (std::size_t index = 1; index < paths.size(); ++index) if (material.*paths[index] != (*gpu->source)[index]) return false;
			if (Detail::OpacityTexture(material) != (*gpu->source)[0]) return false;
			return (*gpu->source)[5] == (material.transparent ? "blended" : "masked");
		}

		void PrepareMaterial(GpuMeshMaterial& gpu, const Material& material, int mode, const std::shared_ptr<const Material>& snapshot) {
			if (gpu.uniformsReady && gpu.mode == mode && gpu.preparedMasked == gpu.material->masked && (snapshot ? gpu.cachedMaterial == snapshot : gpu.cachedMaterial && gpu.cachedMaterial->Key() == material.Key())) return;
			static const Material emptyMaterial;
			const auto& previous = gpu.cachedMaterial ? *gpu.cachedMaterial : emptyMaterial;
			const bool modeChanged = gpu.mode != mode || (previous.baseTexturePath != material.baseTexturePath && (AlignedPath(previous.baseTexturePath) || AlignedPath(material.baseTexturePath)));
			const bool vertexChanged = modeChanged || previous.vertexModifierSource != material.vertexModifierSource;
			const bool interfaceChanged = previous.fragmentNormalSource.empty() != material.fragmentNormalSource.empty();
			if (vertexChanged || interfaceChanged) { gpu.mainVertex = nullptr; gpu.mainPipelines = {}; gpu.shadowPipelines = {}; }
			if (modeChanged || previous.fragmentNormalSource != material.fragmentNormalSource || previous.depthSurfaceSource != material.depthSurfaceSource || gpu.preparedMasked != gpu.material->masked || gpu.preparedTransparent != material.transparent) { gpu.mainFragment = nullptr; gpu.mainPipelines = {}; gpu.shadowPipelines = {}; }
			gpu.mode = mode; gpu.preparedMasked = gpu.material->masked; gpu.preparedTransparent = material.transparent;
			gpu.cachedMaterial = snapshot ? snapshot : std::make_shared<Material>(material);
			gpu.uniformsReady = true;
			Uint32 materialFlags = gpu.material->flags;
			if (material.normalScale <= 0.0f) materialFlags &= ~1u;
			if (material.displacementScale == 0.0f) materialFlags &= ~8u;
			if (material.unlit) materialFlags |= 16u;
			if (material.transparent) materialFlags |= 256u;
			FragmentUniforms& fragment = gpu.fragment;
			fragment.lightingParameters[0] = static_cast<float>(materialFlags);
			fragment.lightingParameters[1] = std::clamp(material.opacity, 0.0f, 1.0f);
			fragment.baseColor[0] = material.baseColor.x;
			fragment.baseColor[1] = material.baseColor.y;
			fragment.baseColor[2] = material.baseColor.z;
			fragment.baseColor[3] = std::clamp(material.metallic, 0.0f, 1.0f);
			fragment.surfaceParameters[0] = std::clamp(material.roughness, 0.0f, 1.0f);
			fragment.surfaceParameters[1] = std::max(material.normalScale, 0.0f);
			fragment.surfaceParameters[2] = std::clamp(material.aoStrength, 0.0f, 1.0f);
			fragment.surfaceParameters[3] = material.flipNormalY ? -1.0f : 1.0f;
			fragment.emissive[0] = std::isfinite(material.emissive.x) ? std::max(material.emissive.x, 0.0f) : 0.0f;
			fragment.emissive[1] = std::isfinite(material.emissive.y) ? std::max(material.emissive.y, 0.0f) : 0.0f;
			fragment.emissive[2] = std::isfinite(material.emissive.z) ? std::max(material.emissive.z, 0.0f) : 0.0f;
			std::memcpy(fragment.customData, material.customData.data(), sizeof(fragment.customData));
			gpu.uv[0] = material.uvScale[0];
			gpu.uv[1] = material.uvScale[1];
			gpu.uv[2] = material.uvOffset[0];
			gpu.uv[3] = material.uvOffset[1];
			gpu.displacementScale = (gpu.material->flags & 8u) ? material.displacementScale : 0.0f;
		}

		GpuMesh& GetMesh(Mesh* mesh, std::uint64_t generation) {
			GpuMesh& gpuMesh = gpuMeshes.try_emplace(mesh).first->second;
			if (generation && gpuMesh.renderGeneration == generation) return gpuMesh;
			AcquireLightingPage(gpuMesh, mesh->bakedLighting);
			if (mesh->data.vertices.empty() || mesh->data.indices.empty()) {
				if (!gpuMesh.cpuGeometryDiscarded) gpuMesh.indexCount = 0;
			}
			else if (!gpuMesh.vertexBuffer || gpuMesh.geometryDirty) UploadMesh(mesh->data, gpuMesh);
			const bool uploadInstances = gpuMesh.instanceSource != mesh->instances.data() || gpuMesh.instanceSourceCount != mesh->instances.size() || gpuMesh.instanceSourceRevision != mesh->instanceRevision || gpuMesh.instanceGeometryRevision != mesh->revision || gpuMesh.instanceSourceInstanced != mesh->instanced || !gpuMesh.instanceBuffer;
			if (!mesh->instanced || mesh->instances.empty()) {
				gpuMesh.uploadedInstanceCount = 0;
				gpuMesh.instanceSourceInstanced = mesh->instanced;
			}
			else if (uploadInstances && mesh->instances.size() <= std::numeric_limits<Uint32>::max() / sizeof(GpuInstance)) {
				instanceScratch.resize(mesh->instances.size());
				for (std::size_t index = 0; index < mesh->instances.size(); ++index) {
					const auto& instance = mesh->instances[index];
					const Vector4 rotation = Quaternion(instance.rotation);
					instanceScratch[index] = {{instance.position.x, instance.position.y, instance.position.z}, {rotation.x, rotation.y, rotation.z, rotation.w}, {instance.scale.x, instance.scale.y, instance.scale.z}, {instance.customData[0], instance.customData[1], instance.customData[2], instance.customData[3]}};
				}
				const Uint32 size = static_cast<Uint32>(instanceScratch.size() * sizeof(GpuInstance));
				SDL_GPUBuffer* reusable = gpuMesh.instanceCapacity >= size ? gpuMesh.instanceBuffer : nullptr;
				if (SDL_GPUBuffer* next = UploadBuffer(SDL_GPU_BUFFERUSAGE_VERTEX, instanceScratch.data(), size, reusable, &gpuMesh.instanceTransfer)) {
					if (!reusable) {
						ReleaseBuffer(gpuDevice, gpuMesh.instanceBuffer);
						gpuMesh.instanceCapacity = size;
					}
					gpuMesh.instanceBuffer = next;
					gpuMesh.instanceSource = mesh->instances.data();
					gpuMesh.instanceSourceCount = mesh->instances.size();
					gpuMesh.instanceSourceRevision = mesh->instanceRevision;
					gpuMesh.instanceGeometryRevision = mesh->revision;
					gpuMesh.instanceSourceInstanced = true;
					gpuMesh.uploadedInstanceCount = static_cast<Uint32>(mesh->instances.size());
				}
			}
			const std::size_t materialCount = mesh->MaterialCount();
			if (gpuMesh.materialsDirty || gpuMesh.materials.size() != materialCount) {
				gpuMesh.materialsDirty = false;
				while (gpuMesh.materials.size() > materialCount) {
					ReleaseMaterial(gpuMesh.materials.back().material);
					gpuMesh.materials.pop_back();
				}
				gpuMesh.materials.resize(materialCount);
				const auto source = mesh->owner ? meshSources.find(mesh->owner) : meshSources.end();
				const bool snapshots = source != meshSources.end() && source->second.mesh == mesh;
				for (std::size_t index = 0; index < materialCount; ++index) {
					auto& gpuMaterial = gpuMesh.materials[index];
					const auto& material = mesh->GetMaterial(index);
					if (!MatchesMaterial(gpuMaterial.material, material)) {
						GpuMaterial* next = AcquireMaterial(material);
						ReleaseMaterial(gpuMaterial.material);
						gpuMaterial.material = next;
						gpuMaterial.uniformsReady = false;
					}
					PrepareMaterial(gpuMaterial, material, mesh->IsSkinned() ? 2 : mesh->instanced ? 1 : 0, snapshots && index < source->second.observedMaterials.size() ? source->second.observedMaterials[index] : nullptr);
					gpuMaterial.sortKey = (gpuMaterial.material->masked ? 2 : 0) + (mesh->cullBackfaces ? 1 : 0);
				}
			}
			gpuMesh.renderGeneration = generation;
			return gpuMesh;
		}

		GpuSkeleton& GetSkeleton(Skeleton* skeleton) {
			GpuSkeleton& gpuSkeleton = gpuSkeletons[skeleton];
			const auto& matrices = skeleton->PoseMatrices();
			const auto versions = Detail::SkeletonAccess::PaletteVersions(*skeleton);
			if ((gpuSkeleton.paletteVersions == versions && gpuSkeleton.poseBuffer) || matrices.empty()) return gpuSkeleton;
			const Uint32 size = static_cast<Uint32>(matrices.size() * sizeof(Math::Matrix4));
			SDL_GPUBuffer* reusable = gpuSkeleton.poseCapacity >= size ? gpuSkeleton.poseBuffer : nullptr;
			SDL_GPUBuffer* next = UploadBuffer(SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ, matrices.data(), size, reusable, &gpuSkeleton.poseTransfer);
			if (!next) return gpuSkeleton;
			if (!reusable) {
				ReleaseBuffer(gpuDevice, gpuSkeleton.poseBuffer);
				gpuSkeleton.poseCapacity = size;
			}
			gpuSkeleton.poseBuffer = next;
			gpuSkeleton.paletteVersions = versions;
			return gpuSkeleton;
		}

		void PrepareGpuDraw(DrawState& state, std::uint64_t generation) {
			if (state.gpuGeneration == generation) return;
			state.gpu = &GetMesh(state.mesh, generation);
			state.gpuSkeleton = state.skeleton ? &GetSkeleton(state.skeleton) : nullptr;
			state.gpuGeneration = generation;
		}

		bool UpdateBatchMaterial(const Object& object, const Mesh& mesh, const MeshSource& source) {
			if (mesh.instanced || source.observedMaterials.size() != mesh.MaterialCount()) return false;
			std::vector<std::pair<StaticBatch*, const Material*>> updates;
			for (const auto& batch : staticBatches) {
				if (std::find(batch->contributors.begin(), batch->contributors.end(), &object) == batch->contributors.end()) continue;
				if (batch->owner != &object) return false;
				const Material* replacement = nullptr;
				for (std::size_t index = 0; index < source.observedMaterials.size(); ++index) {
					if (source.observedMaterials[index]->Key() != batch->mesh.material.Key()) continue;
					const auto& material = mesh.GetMaterial(index);
					if (replacement && replacement->Key() != material.Key()) return false;
					replacement = &material;
				}
				if (!replacement) return false;
				updates.emplace_back(batch.get(), replacement);
			}
			if (updates.empty()) return false;
			for (const auto& update : updates) {
				update.first->mesh.material = *update.second;
				gpuMeshes[&update.first->mesh].materialsDirty = true;
			}
			return true;
		}

		MeshSource* UpdateMeshSource(Object& object, int cellSize, bool rebuildAll) {
			Mesh* mesh = object.GetComponent<Mesh>();
			if (!mesh) return nullptr;
			Skeleton* skeleton = mesh->IsSkinned() ? object.GetComponent<Skeleton>() : nullptr;
			sceneTriangleCount += mesh->data.indices.size() / 3 * (mesh->instanced ? mesh->instances.size() : 1);
			auto [entry, inserted] = meshSources.try_emplace(&object);
			auto& source = entry->second;
			source.seen = true;
			source.body = object.GetComponent<PhysicsBody>();
			const bool meshChanged = inserted || source.mesh != mesh;
			const bool geometryChanged = meshChanged || !source.geometry.Matches(*mesh);
			const bool transformChanged = inserted || !SameTRS(source.observedTransform, object.transform);
			const bool instancesChanged = meshChanged || source.observedInstanced != mesh->instanced || source.instanceData != mesh->instances.data() || source.instanceCount != mesh->instances.size() || source.instanceRevision != mesh->instanceRevision || source.instanceGeometryRevision != mesh->revision;
			const bool sectionsChanged = inserted || !SameSections(source.observedSections, mesh->sections);
			const bool paddingChanged = inserted || !Same(source.observedPadding, mesh->vertexBoundsPadding);
			const bool flagsChanged = inserted || source.observedStatic != object.renderStatic || source.observedInstanced != mesh->instanced || source.observedCull != mesh->cullBackfaces || source.observedAnimated != mesh->vertexAnimated || source.observedCast != mesh->castShadows;
			bool materialsChanged = inserted || source.observedMaterials.size() != mesh->MaterialCount();
			bool displacementChanged = materialsChanged;
			if (!materialsChanged) for (std::size_t index = 0; index < mesh->MaterialCount(); ++index) {
				const auto& before = *source.observedMaterials[index]; const auto& after = mesh->GetMaterial(index);
				if (before.Key() == after.Key()) continue;
				materialsChanged = true;
				displacementChanged = displacementChanged || before.displacementTexturePath != after.displacementTexturePath || before.displacementScale != after.displacementScale;
			}
			if (geometryChanged) source.dataValid = mesh->data.Validate();
			if (geometryChanged || sectionsChanged || materialsChanged) source.sectionsValid = Mesh::ValidateSections(mesh->data.indices.size(), mesh->materials.size(), mesh->sections);
			const bool valid = source.dataValid && source.sectionsValid && (!mesh->IsSkinned() || ValidateSkinPairing(mesh, skeleton));
			const bool pairingChanged = geometryChanged || source.observedSkeleton != skeleton;
			const bool spatialChanged = geometryChanged || transformChanged;
			const bool batched = valid && object.renderStatic && !mesh->instanced && IsBatchable(*mesh);
			const bool batchChanged = source.batched != batched || (batched && (geometryChanged || transformChanged || sectionsChanged || flagsChanged || paddingChanged || materialsChanged || rebuildAll));
			bool reusedBatchMaterial = false;
			if (source.batched && batched && materialsChanged && !rebuildAll && !spatialChanged && !sectionsChanged && !flagsChanged && !paddingChanged) reusedBatchMaterial = UpdateBatchMaterial(object, *mesh, source);
			if (batchChanged && !reusedBatchMaterial) dirtyCells.insert(source.cells.begin(), source.cells.end());
			if (source.mesh && (meshChanged || source.batched != batched)) ReleaseMesh(source.mesh);
			else if (!batched && geometryChanged) ReleaseMesh(mesh, true);
			if (materialsChanged || flagsChanged || geometryChanged) if (const auto gpu = gpuMeshes.find(mesh); gpu != gpuMeshes.end()) gpu->second.materialsDirty = true;
			if (geometryChanged || instancesChanged || paddingChanged || displacementChanged) meshBounds.erase(mesh);
			if (geometryChanged && batched) { geometryBounds.erase(mesh); skinBounds.erase(mesh); }
			if (pairingChanged || spatialChanged || instancesChanged || sectionsChanged || flagsChanged || paddingChanged || materialsChanged) source.drawReady = false;
			source.mesh = mesh;
			source.batched = batched;
			if (spatialChanged || rebuildAll || !batched) {
				source.cells.clear(); source.triangleCells.clear(); source.positionReady.clear(); source.normalReady.clear();
			}
			if (batched && (spatialChanged || rebuildAll || source.cells.empty())) PrepareSourceCells(source, object, cellSize);
			if (batchChanged && !reusedBatchMaterial) dirtyCells.insert(source.cells.begin(), source.cells.end());
			source.geometry.Set(*mesh); source.observedTransform = object.transform;
			if (materialsChanged) {
				source.observedMaterials.resize(mesh->MaterialCount());
				for (std::size_t index = 0; index < mesh->MaterialCount(); ++index) source.observedMaterials[index] = std::make_shared<Material>(mesh->GetMaterial(index));
			}
			if (sectionsChanged) source.observedSections = mesh->sections;
			source.observedStatic = object.renderStatic; source.observedInstanced = mesh->instanced; source.observedCull = mesh->cullBackfaces; source.observedAnimated = mesh->vertexAnimated; source.observedCast = mesh->castShadows;
			source.observedPadding = mesh->vertexBoundsPadding; source.observedSkeleton = skeleton;
			source.instanceData = mesh->instances.data(); source.instanceCount = mesh->instances.size(); source.instanceRevision = mesh->instanceRevision; source.instanceGeometryRevision = mesh->revision;
			return valid ? &source : nullptr;
		}

		SDL_GPUTexture* UploadReflectionCaptures(const std::vector<std::shared_ptr<const ReflectionCapture>>& captures) {
			if (captures.empty() || captures.size() > 341) return nullptr;
			const int resolution = captures.front()->resolution, levels = captures.front()->levels;
			if (resolution <= 0 || levels <= 0 || (resolution >> (levels - 1)) <= 0) return nullptr;
			std::size_t captureTexels = 0;
			for (int level = 0; level < levels; ++level) captureTexels += static_cast<std::size_t>(6) * (resolution >> level) * (resolution >> level);
			std::uint64_t totalBytes = 0;
			for (const auto& capture : captures) {
				if (!capture || capture->resolution != resolution || capture->levels != levels || capture->texels.size() != captureTexels) return nullptr;
				for (int level = 0; level < levels; ++level) for (int face = 0; face < 6; ++face) {
					totalBytes = (totalBytes + 255u) & ~std::uint64_t{255};
					totalBytes += static_cast<std::uint64_t>(resolution >> level) * (resolution >> level) * sizeof(std::uint32_t);
				}
			}
			if (totalBytes > std::numeric_limits<Uint32>::max()) return nullptr;
			SDL_GPUTextureCreateInfo info{};
			info.type = SDL_GPU_TEXTURETYPE_CUBE_ARRAY;
			info.format = SDL_GPU_TEXTUREFORMAT_R11G11B10_UFLOAT;
			info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
			info.width = static_cast<Uint32>(resolution);
			info.height = static_cast<Uint32>(resolution);
			info.layer_count_or_depth = static_cast<Uint32>(captures.size() * 6);
			info.num_levels = static_cast<Uint32>(levels);
			info.sample_count = SDL_GPU_SAMPLECOUNT_1;
			SDL_GPUTexture* texture = CreateTextureResource(gpuDevice, info);
			if (!texture) return nullptr;
			BeginUploadAccounting(static_cast<Uint32>(totalBytes));
			TransferBufferOwner transfer{gpuDevice, CreateTransferBuffer(gpuDevice, static_cast<Uint32>(totalBytes))};
			auto* mapped = transfer.buffer ? static_cast<std::uint8_t*>(SDL_MapGPUTransferBuffer(gpuDevice, transfer.buffer, false)) : nullptr;
			if (!mapped) {
				ReleaseTexture(gpuDevice, texture);
				return nullptr;
			}
			std::uint64_t offset = 0;
			for (const auto& capture : captures) {
				std::size_t source = 0;
				for (int level = 0; level < levels; ++level) for (int face = 0; face < 6; ++face) {
					offset = (offset + 255u) & ~std::uint64_t{255};
					const std::size_t texels = static_cast<std::size_t>(resolution >> level) * (resolution >> level);
					std::memcpy(mapped + offset, capture->texels.data() + source, texels * sizeof(std::uint32_t));
					source += texels;
					offset += texels * sizeof(std::uint32_t);
				}
			}
			SDL_UnmapGPUTransferBuffer(gpuDevice, transfer.buffer);
			SDL_GPUCopyPass* pass = BeginUploads();
			if (!pass) {
				ReleaseTexture(gpuDevice, texture);
				return nullptr;
			}
			offset = 0;
			for (std::size_t capture = 0; capture < captures.size(); ++capture) {
				for (int level = 0; level < levels; ++level) for (int face = 0; face < 6; ++face) {
					offset = (offset + 255u) & ~std::uint64_t{255};
					const Uint32 size = static_cast<Uint32>(resolution >> level);
					SDL_GPUTextureTransferInfo sourceInfo{};
					sourceInfo.transfer_buffer = transfer.buffer;
					sourceInfo.offset = static_cast<Uint32>(offset);
					sourceInfo.pixels_per_row = size;
					sourceInfo.rows_per_layer = size;
					SDL_GPUTextureRegion destination{};
					destination.texture = texture;
					destination.mip_level = static_cast<Uint32>(level);
					destination.layer = static_cast<Uint32>(capture * 6 + face);
					destination.w = size;
					destination.h = size;
					destination.d = 1;
					SDL_UploadToGPUTexture(pass, &sourceInfo, &destination, false);
					offset += static_cast<std::uint64_t>(size) * size * sizeof(std::uint32_t);
				}
			}
			transfer.RetainForUpload();
			return texture;
		}

		void UpdateSceneResources(Scene& scene) {
			renderItems.clear(); visibleItems.clear();
			if (scene.ReflectionCaptures() != reflectionCaptures) {
				ReleaseTexture(gpuDevice, reflectionTexture);
				reflectionCaptures = scene.ReflectionCaptures();
				reflectionTexture = UploadReflectionCaptures(reflectionCaptures);
				if (!reflectionTexture) reflectionCaptures.clear();
				batchCellSize = -1;
			}
			const bool rebuildAll = batchCellSize != scene.cellSize;
			dirtyCells.swap(pendingDirtyCells);
			pendingDirtyCells.clear();
			sceneTriangleCount = 0;
			for (auto& [object, source] : meshSources) source.seen = false;
			meshEntries.clear();
			for (const auto& object : scene.Objects()) {
				if (!object->initializedForApp) continue;
				if (auto* source = UpdateMeshSource(*object, scene.cellSize, rebuildAll)) meshEntries.push_back({object.get(), source});
			}
			for (auto entry = meshSources.begin(); entry != meshSources.end();) {
				if (!entry->second.seen) {
					dirtyCells.insert(entry->second.cells.begin(), entry->second.cells.end());
					if (entry->second.state.staticCaster) staticShadowChanges.push_back(entry->second.state.bounds);
					ReleaseMesh(entry->second.mesh);
					entry = meshSources.erase(entry);
				}
				else ++entry;
			}
			if (rebuildAll) staticShadowReset = true;
			if (rebuildAll || !dirtyCells.empty()) BuildStaticBatches(scene, rebuildAll);
			batchCellSize = scene.cellSize;
		}


	}

	constexpr SDL_GPUColorTargetBlendState StraightAlphaBlendState() {
		SDL_GPUColorTargetBlendState blend{};
		blend.enable_blend = true;
		blend.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
		blend.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
		blend.color_blend_op = SDL_GPU_BLENDOP_ADD;
		blend.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
		blend.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
		blend.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
		return blend;
	}

	constexpr SDL_GPUColorTargetBlendState PremultipliedAlphaBlendState() {
		SDL_GPUColorTargetBlendState blend{};
		blend.enable_blend = true;
		blend.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
		blend.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
		blend.color_blend_op = SDL_GPU_BLENDOP_ADD;
		blend.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
		blend.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
		blend.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
		return blend;
	}

	SDL_GPUShader* CreateShader(SDL_GPUDevice* gpuDevice, const ShaderCode& shader, SDL_GPUShaderStage stage, Uint32 samplerCount = 0, Uint32 uniformBufferCount = 0, Uint32 storageBufferCount = 0) {
		SDL_GPUShaderCreateInfo shaderInfo{};
		shaderInfo.code_size = shader.size;
		shaderInfo.code = shader.bytes;
		shaderInfo.entrypoint = "main0";
		shaderInfo.format = gpuBackend.shaderFormat;
		shaderInfo.stage = stage;
		shaderInfo.num_samplers = samplerCount;
		shaderInfo.num_uniform_buffers = uniformBufferCount;
		shaderInfo.num_storage_buffers = storageBufferCount;
		return SDL_CreateGPUShader(gpuDevice, &shaderInfo);
	}

	SDL_GPUShader* CreateShaderFromSource(SDL_GPUDevice* gpuDevice, const char* source, SDL_GPUShaderStage stage, Uint32 samplerCount = 0, Uint32 uniformBufferCount = 0, Uint32 storageBufferCount = 0) {
		const ShaderCode shader = PrepareShaderCode(source, stage == SDL_GPU_SHADERSTAGE_VERTEX ? L"vs_6_0" : L"ps_6_0");
		if (!shader.bytes) return nullptr;
		return CreateShader(gpuDevice, shader, stage, samplerCount, uniformBufferCount, storageBufferCount);
	}

	SDL_GPUTexture* UploadTexture(SDL_GPUDevice* gpuDevice, int width, int height, const void* pixels, SDL_GPUTextureFormat format, Uint32 stride, Uint32 rowPitch, bool mipmaps, bool masked, bool blended) {
		const std::uint64_t checkedRowBytes = static_cast<std::uint64_t>(std::max(width, 0)) * stride;
		if (width <= 0 || height <= 0 || !pixels || !stride || SDL_CalculateGPUTextureFormatSize(format, static_cast<Uint32>(width), 1, 1) != checkedRowBytes || checkedRowBytes > std::numeric_limits<Uint32>::max() || (rowPitch && rowPitch < checkedRowBytes) || (mipmaps && (masked || blended) && stride != 4)) {
			SDL_Log("Invalid texture upload");
			return nullptr;
		}
		const bool generateOnGpu = mipmaps && !masked && !blended && stride == 4;
		SDL_GPUTextureCreateInfo textureInfo{};
		textureInfo.type = SDL_GPU_TEXTURETYPE_2D;
		textureInfo.format = format;
		textureInfo.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | (generateOnGpu ? SDL_GPU_TEXTUREUSAGE_COLOR_TARGET : 0);
		textureInfo.width = width;
		textureInfo.height = height;
		textureInfo.layer_count_or_depth = 1;
		textureInfo.num_levels = 1;
		if (mipmaps) for (int size = std::max(width, height); size > 1; size /= 2) ++textureInfo.num_levels;
		textureInfo.sample_count = SDL_GPU_SAMPLECOUNT_1;
		const Uint32 uploadLevels = generateOnGpu ? 1 : textureInfo.num_levels;
		const Uint32 rowBytes = static_cast<Uint32>(checkedRowBytes);
		if (!rowPitch) rowPitch = rowBytes;
		std::uint64_t checkedTotalBytes = 0;
		for (Uint32 level = 0; level < uploadLevels; ++level) {
			checkedTotalBytes = (checkedTotalBytes + 255u) & ~std::uint64_t{255};
			checkedTotalBytes += static_cast<std::uint64_t>(std::max(1, width >> level)) * std::max(1, height >> level) * stride;
		}
		if (checkedTotalBytes > std::numeric_limits<Uint32>::max()) {
			SDL_Log("Texture exceeds GPU upload size");
			return nullptr;
		}
		const Uint32 totalBytes = static_cast<Uint32>(checkedTotalBytes);
		SDL_GPUTexture* texture = CreateTextureResource(gpuDevice, textureInfo);
		if (!texture) return nullptr;
		BeginUploadAccounting(totalBytes);
		TransferBufferOwner transfer{gpuDevice, CreateTransferBuffer(gpuDevice, totalBytes)};
		auto* mappedPixels = transfer.buffer ? static_cast<std::uint8_t*>(SDL_MapGPUTransferBuffer(gpuDevice, transfer.buffer, false)) : nullptr;
		if (!mappedPixels) {
			SDL_Log("Map texture transfer buffer: %s", SDL_GetError());
			ReleaseTexture(gpuDevice, texture);
			return nullptr;
		}
		if (rowPitch == rowBytes) std::memcpy(mappedPixels, pixels, static_cast<std::size_t>(rowBytes) * height);
		else for (int row = 0; row < height; ++row) std::memcpy(mappedPixels + static_cast<std::size_t>(row) * rowBytes, static_cast<const std::uint8_t*>(pixels) + static_cast<std::size_t>(row) * rowPitch, rowBytes);
		float targetCoverage = 0.0f;
		if (masked && mipmaps) {
			for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(width) * height; ++pixel) if (mappedPixels[pixel * 4 + 3] >= 128) targetCoverage += 1.0f;
			targetCoverage /= static_cast<float>(static_cast<std::uint64_t>(width) * height);
		}
		std::uint64_t offset = 0;
		std::uint64_t previousOffset = 0;
		for (Uint32 level = 0; level < uploadLevels; ++level) {
			offset = (offset + 255u) & ~std::uint64_t{255};
			const int levelWidth = std::max(1, width >> level);
			const int levelHeight = std::max(1, height >> level);
			auto* destinationPixels = mappedPixels + offset;
			if (level > 0) {
				const int previousWidth = std::max(1, width >> (level - 1));
				const int previousHeight = std::max(1, height >> (level - 1));
				const auto* sourcePixels = mappedPixels + previousOffset;
				static const auto linearColors = [] {
					std::array<float, 256> colors{};
					for (int value = 0; value < 256; ++value) {
						const float color = value / 255.0f;
						colors[value] = color <= 0.04045f ? color / 12.92f : std::pow((color + 0.055f) / 1.055f, 2.4f);
					}
					return colors;
				}();
				static const auto encodedColors = [] {
					std::array<std::uint8_t, 4096> colors{};
					for (int value = 0; value < 4096; ++value) {
						const float color = value / 4095.0f;
						colors[value] = static_cast<std::uint8_t>(std::round(255.0f * (color <= 0.0031308f ? color * 12.92f : 1.055f * std::pow(color, 1.0f / 2.4f) - 0.055f)));
					}
					return colors;
				}();
				std::vector<int> xBounds(static_cast<std::size_t>(levelWidth) + 1), yBounds(static_cast<std::size_t>(levelHeight) + 1);
				for (int x = 0; x <= levelWidth; ++x) xBounds[x] = static_cast<std::int64_t>(x) * previousWidth / levelWidth;
				for (int y = 0; y <= levelHeight; ++y) yBounds[y] = static_cast<std::int64_t>(y) * previousHeight / levelHeight;
				std::array<Uint32, 256> histogram{};
				for (int y = 0; y < levelHeight; ++y) for (int x = 0; x < levelWidth; ++x) {
					if (stride == 1) {
						Uint32 sum = 0, samples = 0;
						for (int sampleY = yBounds[y]; sampleY < yBounds[y + 1]; ++sampleY)
						for (int sampleX = xBounds[x]; sampleX < xBounds[x + 1]; ++sampleX) { sum += sourcePixels[static_cast<std::size_t>(sampleY) * previousWidth + sampleX]; ++samples; }
						destinationPixels[static_cast<std::size_t>(y) * levelWidth + x] = static_cast<std::uint8_t>((sum + samples / 2) / samples);
					}
					else {
						float colors[3]{};
						float alpha = 0.0f;
						int samples = 0;
						for (int sampleY = yBounds[y]; sampleY < yBounds[y + 1]; ++sampleY) {
							for (int sampleX = xBounds[x]; sampleX < xBounds[x + 1]; ++sampleX) {
								const auto* pixel = sourcePixels + (static_cast<std::size_t>(sampleY) * previousWidth + sampleX) * 4;
								for (int channel = 0; channel < 3; ++channel) colors[channel] += linearColors[pixel[channel]] * pixel[3];
								alpha += pixel[3];
								++samples;
							}
						}
						auto* pixel = destinationPixels + (static_cast<std::size_t>(y) * levelWidth + x) * 4;
						for (int channel = 0; channel < 3; ++channel) pixel[channel] = encodedColors[std::clamp(static_cast<int>(std::round(alpha > 0.0f ? colors[channel] / alpha * 4095.0f : 0.0f)), 0, 4095)];
						pixel[3] = static_cast<std::uint8_t>(std::round(alpha / samples));
						if (masked) ++histogram[pixel[3]];
					}
				}
				if (masked) {
					std::array<Uint32, 257> suffix{};
					for (int alpha = 255; alpha >= 0; --alpha) suffix[alpha] = suffix[alpha + 1] + histogram[alpha];
					float low = 0.0f, high = 256.0f, bestScale = 1.0f, bestError = std::numeric_limits<float>::max();
					for (int iteration = 0; iteration < 14; ++iteration) {
						const float scale = iteration == 0 ? 1.0f : (low + high) * 0.5f;
						int first = 1, end = 256;
						while (first < end) {
							const int middle = first + (end - first) / 2;
							if (middle * scale >= 127.5f) end = middle;
							else first = middle + 1;
						}
						const Uint32 covered = suffix[first];
						const float coverage = static_cast<float>(covered) / (static_cast<std::uint64_t>(levelWidth) * levelHeight);
						const float error = std::abs(coverage - targetCoverage);
						if (error < bestError) { bestError = error; bestScale = scale; }
						if (coverage < targetCoverage) low = scale;
						else high = scale;
					}
					for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(levelWidth) * levelHeight; ++pixel) destinationPixels[pixel * 4 + 3] = static_cast<std::uint8_t>(std::min(255.0f, std::round(destinationPixels[pixel * 4 + 3] * bestScale)));
				}
			}
			previousOffset = offset;
			offset += static_cast<std::uint64_t>(levelWidth) * levelHeight * stride;
		}
		SDL_UnmapGPUTransferBuffer(gpuDevice, transfer.buffer);
		SDL_GPUCopyPass* pass = BeginUploads();
		if (!pass) {
			ReleaseTexture(gpuDevice, texture);
			return nullptr;
		}
		offset = 0;
		for (Uint32 level = 0; level < uploadLevels; ++level) {
			offset = (offset + 255u) & ~std::uint64_t{255};
			SDL_GPUTextureTransferInfo source{};
			source.transfer_buffer = transfer.buffer;
			source.offset = static_cast<Uint32>(offset);
			source.pixels_per_row = std::max(1, width >> level);
			source.rows_per_layer = std::max(1, height >> level);
			SDL_GPUTextureRegion destination{};
			destination.texture = texture;
			destination.mip_level = level;
			destination.w = source.pixels_per_row;
			destination.h = source.rows_per_layer;
			destination.d = 1;
			SDL_UploadToGPUTexture(pass, &source, &destination, false);
			offset += static_cast<std::uint64_t>(destination.w) * destination.h * stride;
		}
		transfer.RetainForUpload();
		if (generateOnGpu && textureInfo.num_levels > 1) {
			SDL_EndGPUCopyPass(uploadPass);
			uploadPass = nullptr;
			SDL_GenerateMipmapsForGPUTexture(uploadCommandBuffer, texture);
		}
		return texture;
	}

	SDL_GPUTexture* CreateTexture(SDL_GPUDevice* gpuDevice, int width, int height, const std::uint8_t* pixels) {
		return CreateTexture(gpuDevice, width, height, pixels, false);
	}

	SDL_GPUTexture* CreateTexture(SDL_GPUDevice* gpuDevice, int width, int height, const std::uint8_t* pixels, bool srgb) {
		return UploadTexture(gpuDevice, width, height, pixels, srgb ? SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB : SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 4);
	}

	static void RegisterTexture(const std::string& key, SDL_GPUTexture* texture, bool masked) {
		auto& entry = *textures.emplace(key, CachedTexture{texture, 1, masked, nullptr}).first;
		entry.second.key = &entry.first;
		textureEntries.emplace(texture, &entry.second);
	}

	SDL_GPUTexture* UploadMaterialArray(const TextureAccess::Resource& image, bool srgb, bool mipmaps) {
		if (!gpuDevice || image.width <= 0 || image.height <= 0 || !image.layers || image.layers > std::numeric_limits<Uint32>::max() || image.pixels.size() > std::numeric_limits<Uint32>::max()) return nullptr;
		const std::uint64_t layerBytes = static_cast<std::uint64_t>(image.width) * image.height * 4;
		const std::uint64_t layerStride = (layerBytes + 255u) & ~std::uint64_t{255};
		if (layerStride > std::numeric_limits<Uint32>::max() / image.layers) return nullptr;
		const Uint32 bytes = static_cast<Uint32>(layerStride * image.layers);
		SDL_GPUTextureCreateInfo info{};
		info.type = SDL_GPU_TEXTURETYPE_2D_ARRAY;
		info.format = srgb ? SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB : SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
		info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | (mipmaps ? SDL_GPU_TEXTUREUSAGE_COLOR_TARGET : 0);
		info.width = image.width;
		info.height = image.height;
		info.layer_count_or_depth = static_cast<Uint32>(image.layers);
		info.num_levels = 1;
		if (mipmaps) for (int size = std::max(image.width, image.height); size > 1; size /= 2) ++info.num_levels;
		info.sample_count = SDL_GPU_SAMPLECOUNT_1;
		SDL_GPUTexture* texture = CreateTextureResource(gpuDevice, info);
		if (!texture) return nullptr;
		BeginUploadAccounting(bytes);
		TransferBufferOwner transfer{gpuDevice, CreateTransferBuffer(gpuDevice, bytes)};
		void* pixels = transfer.buffer ? SDL_MapGPUTransferBuffer(gpuDevice, transfer.buffer, false) : nullptr;
		SDL_GPUCopyPass* pass = pixels ? BeginUploads() : nullptr;
		if (!pass) {
			if (pixels) SDL_UnmapGPUTransferBuffer(gpuDevice, transfer.buffer);
			ReleaseTexture(gpuDevice, texture);
			return nullptr;
		}
		for (std::size_t layer = 0; layer < image.layers; ++layer) std::memcpy(static_cast<std::uint8_t*>(pixels) + layer * layerStride, image.pixels.data() + layer * layerBytes, static_cast<std::size_t>(layerBytes));
		SDL_UnmapGPUTransferBuffer(gpuDevice, transfer.buffer);
		for (Uint32 layer = 0; layer < info.layer_count_or_depth; ++layer) {
			SDL_GPUTextureTransferInfo source{};
			source.transfer_buffer = transfer.buffer;
			source.offset = static_cast<Uint32>(layer * layerStride);
			source.pixels_per_row = image.width;
			source.rows_per_layer = image.height;
			SDL_GPUTextureRegion destination{};
			destination.texture = texture;
			destination.layer = layer;
			destination.w = image.width;
			destination.h = image.height;
			destination.d = 1;
			SDL_UploadToGPUTexture(pass, &source, &destination, false);
		}
		transfer.RetainForUpload();
		if (info.num_levels > 1) {
			SDL_EndGPUCopyPass(uploadPass);
			uploadPass = nullptr;
			SDL_GenerateMipmapsForGPUTexture(uploadCommandBuffer, texture);
		}
		return texture;
	}

	void EnsureGeneratedTexture(const std::string& name, int width, int height, std::vector<std::uint8_t> (*generate)()) {
		if (textures.count(name)) return;
		auto pixels = generate();
		if (width <= 0 || height <= 0 || pixels.size() != static_cast<std::size_t>(width) * height * 4) return;
		if (auto* texture = UploadTexture(gpuDevice, width, height, pixels.data(), SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 4, 0, true)) RegisterTexture(name, texture, false);
	}

	std::filesystem::path ResourcePath(std::string_view fileName) {
		return (ResourceDirectory() / std::string(fileName)).lexically_normal();
	}

	SDL_GPUTexture* LoadTexture(std::string_view fileName) { return LoadTexture(fileName, false); }

	SDL_GPUTexture* LoadTexture(std::string_view fileName, bool srgb) { return LoadTexture(fileName, srgb, srgb); }

	SDL_GPUTexture* LoadTexture(std::string_view fileName, bool srgb, bool mipmaps) { return LoadTexture(fileName, srgb, mipmaps, false); }

	SDL_GPUTexture* LoadTexture(std::string_view fileName, bool srgb, bool mipmaps, bool blended, bool singleChannel) {
		if (BlendPath(fileName) || AlignedPath(fileName)) {
			const std::string key = TextureKey(srgb, mipmaps, blended, singleChannel, fileName);
			if (auto found = textures.find(key); found != textures.end()) { ++found->second.references; return found->second.texture; }
			Texture source(fileName);
			const auto* image = TextureAccess::Data(source);
			if (!image) return nullptr;
			bool masked = false;
			for (std::size_t i = 3; i < image->pixels.size(); i += 4) if (image->pixels[i] < 128) { masked = true; break; }
			SDL_GPUTexture* texture = nullptr;
			if (AlignedPath(fileName)) texture = UploadMaterialArray(*image, srgb, mipmaps);
			else if (singleChannel) {
				std::vector<std::uint8_t> red(image->pixels.size() / 4);
				for (std::size_t i = 0; i < red.size(); ++i) red[i] = image->pixels[i * 4];
				texture = UploadTexture(gpuDevice, image->width, image->height, red.data(), SDL_GPU_TEXTUREFORMAT_R8_UNORM, 1, 0, mipmaps);
			}
			else texture = UploadTexture(gpuDevice, image->width, image->height, image->pixels.data(), srgb ? SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB : SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 4, 0, mipmaps, srgb && masked && !blended, srgb && blended);
			if (texture) RegisterTexture(key, texture, masked);
			return texture;
		}
		if (fileName.substr(0, 10) == "generated:") {
			const auto entry = textures.find(std::string(fileName));
			if (entry == textures.end()) return nullptr;
			++entry->second.references;
			return entry->second.texture;
		}
		const std::string path = ResourcePath(fileName).string();
		const std::string key = TextureKey(srgb, mipmaps, blended, singleChannel, path);
		if (auto found = textures.find(key); found != textures.end()) {
			++found->second.references;
			return found->second.texture;
		}
		SDL_Surface* loadedSurface = SDL_LoadSurface(path.c_str());
		if (!loadedSurface) return nullptr;
		SDL_Surface* rgbaSurface = SDL_ConvertSurface(loadedSurface, SDL_PIXELFORMAT_RGBA32);
		SDL_DestroySurface(loadedSurface);
		if (!rgbaSurface) return nullptr;
		bool masked = false;
		for (int row = 0; row < rgbaSurface->h && !masked && !singleChannel; ++row) {
			const auto* pixels = static_cast<const std::uint8_t*>(rgbaSurface->pixels) + row * rgbaSurface->pitch;
			for (int column = 0; column < rgbaSurface->w; ++column) if (pixels[column * 4 + 3] < 128) {
				masked = true;
				break;
			}
		}
		SDL_GPUTexture* texture = nullptr;
		if (singleChannel) {
			std::vector<std::uint8_t> red(static_cast<std::size_t>(rgbaSurface->w) * rgbaSurface->h);
			for (int row = 0; row < rgbaSurface->h; ++row) {
				const auto* pixels = static_cast<const std::uint8_t*>(rgbaSurface->pixels) + static_cast<std::size_t>(row) * rgbaSurface->pitch;
				for (int column = 0; column < rgbaSurface->w; ++column) red[static_cast<std::size_t>(row) * rgbaSurface->w + column] = pixels[column * 4];
			}
			texture = UploadTexture(gpuDevice, rgbaSurface->w, rgbaSurface->h, red.data(), SDL_GPU_TEXTUREFORMAT_R8_UNORM, 1, static_cast<Uint32>(rgbaSurface->w), mipmaps);
		}
		else texture = UploadTexture(gpuDevice, rgbaSurface->w, rgbaSurface->h, rgbaSurface->pixels, srgb ? SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB : SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, 4, static_cast<Uint32>(rgbaSurface->pitch), mipmaps, srgb && masked && !blended, srgb && blended);
		SDL_DestroySurface(rgbaSurface);
		if (texture) RegisterTexture(key, texture, masked);
		return texture;
	}

	void ReleaseTexture(SDL_GPUDevice* device, SDL_GPUTexture* texture) {
		if (!texture) return;
		if (auto found = textureEntries.find(texture); found != textureEntries.end()) {
			CachedTexture* entry = found->second;
			if (--entry->references) return;
			textureEntries.erase(found);
			textures.erase(*entry->key);
		}
		ReleaseAllocation(texture);
		SDL_ReleaseGPUTexture(device, texture);
	}

	void ReleaseBuffer(SDL_GPUDevice* device, SDL_GPUBuffer* buffer) {
		if (!buffer) return;
		ReleaseAllocation(buffer);
		SDL_ReleaseGPUBuffer(device, buffer);
	}

	SDL_GPUTransferBuffer* CreateTransferBuffer(SDL_GPUDevice* device, Uint32 size) {
		SDL_GPUTransferBufferCreateInfo info{};
		info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
		info.size = size;
		SDL_GPUTransferBuffer* buffer = SDL_CreateGPUTransferBuffer(device, &info);
		if (!buffer) SDL_Log("Create GPU transfer buffer: %s", SDL_GetError());
		return buffer;
	}

	void ReleaseTransferBuffer(SDL_GPUDevice* device, SDL_GPUTransferBuffer* buffer) {
		if (!buffer) return;
		SDL_ReleaseGPUTransferBuffer(device, buffer);
	}

	void RecordUpload(Uint32 size) { uploadedBytes += size; }

	void FlushUploads() {
		if (!uploadCommandBuffer) return;
		if (uploadPass) SDL_EndGPUCopyPass(uploadPass);
		if (!SDL_SubmitGPUCommandBuffer(uploadCommandBuffer)) SDL_Log("Submit upload command buffer: %s", SDL_GetError());
		ReleaseUploadTransfers();
		uploadCommandBuffer = nullptr;
		uploadPass = nullptr;
		uploadBytes = 0;
	}

	SDL_GPUBuffer* CreateBuffer(SDL_GPUDevice* gpuDevice, SDL_GPUBufferUsageFlags usage, Uint32 size) {
		SDL_GPUBufferCreateInfo bufferInfo{};
		bufferInfo.usage = usage;
		bufferInfo.size = size;
		SDL_GPUBuffer* buffer = SDL_CreateGPUBuffer(gpuDevice, &bufferInfo);
		if (!buffer) SDL_Log("Create GPU buffer: %s", SDL_GetError());
		TrackAllocation(buffer, size, false);
		return buffer;
	}

	SDL_GPUSampler* CreateSampler(SDL_GPUDevice* gpuDevice, const SDL_GPUSamplerCreateInfo& samplerInfo) {
		auto* sampler = SDL_CreateGPUSampler(gpuDevice, &samplerInfo);
		if (!sampler) SDL_Log("Create GPU sampler: %s", SDL_GetError());
		return sampler;
	}

	SDL_GPUSampler* CreateMaterialSampler(int anisotropy) {
		SDL_GPUSamplerCreateInfo info{};
		info.min_filter = SDL_GPU_FILTER_LINEAR;
		info.mag_filter = SDL_GPU_FILTER_LINEAR;
		info.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
		info.max_lod = 32.0f;
		info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
		info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
		info.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
		info.enable_anisotropy = anisotropy > 0;
		info.max_anisotropy = static_cast<float>(std::max(anisotropy, 1));
		return CreateSampler(gpuDevice, info);
	}

	SDL_GPUGraphicsPipeline* CreatePipeline(SDL_GPUDevice* gpuDevice, const SDL_GPUGraphicsPipelineCreateInfo& pipelineInfo) {
		auto* pipeline = SDL_CreateGPUGraphicsPipeline(gpuDevice, &pipelineInfo);
		if (!pipeline) SDL_Log("Create GPU pipeline: %s", SDL_GetError());
		return pipeline;
	}

	struct MeshVertexLayout {
		SDL_GPUVertexBufferDescription buffers[2]{};
		SDL_GPUVertexAttribute attributes[9]{};
		Uint32 bufferCount = 1;
		Uint32 attributeCount = 4;
	};

	const MeshVertexLayout* GetMeshVertexLayouts() {
		static const std::array<MeshVertexLayout, 3> layouts = [] {
			std::array<MeshVertexLayout, 3> result{};
			for (int mode = 0; mode < 3; ++mode) {
				result[mode].buffers[0] = {0, sizeof(MeshVertex), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0};
				result[mode].attributes[0] = {0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(MeshVertex, position)};
				result[mode].attributes[1] = {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(MeshVertex, normal)};
				result[mode].attributes[2] = {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(MeshVertex, uv)};
				result[mode].attributes[3] = {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(MeshVertex, color)};
			}
			result[1].buffers[1] = {1, sizeof(GpuInstance), SDL_GPU_VERTEXINPUTRATE_INSTANCE, 0};
			result[1].attributes[4] = {4, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(GpuInstance, position)};
			result[1].attributes[5] = {5, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(GpuInstance, rotation)};
			result[1].attributes[6] = {6, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(GpuInstance, scale)};
			result[1].attributes[7] = {7, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(GpuInstance, customData)};
			result[1].bufferCount = 2;
			result[1].attributeCount = 8;
			result[2].buffers[1] = {1, sizeof(SkinInfluence), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0};
			result[2].attributes[4] = {4, 1, SDL_GPU_VERTEXELEMENTFORMAT_USHORT4, offsetof(SkinInfluence, boneIndices)};
			result[2].attributes[5] = {5, 1, SDL_GPU_VERTEXELEMENTFORMAT_USHORT4_NORM, offsetof(SkinInfluence, weights)};
			result[2].bufferCount = 2;
			result[2].attributeCount = 6;
			for (auto& layout : result) {
				layout.attributes[layout.attributeCount++] = {8, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(MeshVertex, lightingUV)};
			}
			return result;
		}();
		return layouts.data();
	}


	void PrepareFogBackgroundPipeline() {
		if (fogBackgroundPipeline) return;
		ShaderArrayOwner<2> shaders;
		SDL_GPUShader*& vertex = shaders.shaders[0];
		SDL_GPUShader*& fragment = shaders.shaders[1];
		vertex = CreateShaderFromSource(gpuDevice, fogBackgroundVertexShaderSource.c_str(), SDL_GPU_SHADERSTAGE_VERTEX);
		fragment = CreateShaderFromSource(gpuDevice, fogBackgroundFragmentShaderSource.c_str(), SDL_GPU_SHADERSTAGE_FRAGMENT, 1, 2);
		if (!vertex || !fragment) {
			SDL_Log("Volumetric fog background pass unavailable: %s", SDL_GetError());
			return;
		}
		SDL_GPUColorTargetDescription colorTarget{};
		colorTarget.format = pipelineColorFormat;
		SDL_GPUGraphicsPipelineCreateInfo info{};
		info.vertex_shader = vertex;
		info.fragment_shader = fragment;
		info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
		info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
		info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
		info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
		info.target_info.num_color_targets = 1;
		info.target_info.color_target_descriptions = &colorTarget;
		info.target_info.has_depth_stencil_target = true;
		info.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
		fogBackgroundPipeline = CreatePipeline(gpuDevice, info);
	}

	void PrepareColliderDebugPipeline() {
		if (colliderDebugPipeline) return;
		ShaderArrayOwner<2> shaders;
		SDL_GPUShader*& vertex = shaders.shaders[0];
		SDL_GPUShader*& fragment = shaders.shaders[1];
		vertex = CreateShaderFromSource(gpuDevice, vertexSource, SDL_GPU_SHADERSTAGE_VERTEX, 0, 1);
		fragment = CreateShaderFromSource(gpuDevice, fragmentSource, SDL_GPU_SHADERSTAGE_FRAGMENT);
		if (!vertex || !fragment) {
			SDL_Log("Create collider debug shader: %s", SDL_GetError());
			return;
		}
		SDL_GPUVertexBufferDescription bufferDescription{0, sizeof(Vector3), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0};
		SDL_GPUVertexAttribute attribute{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0};
		SDL_GPUColorTargetDescription colorTarget{};
		colorTarget.format = pipelineColorFormat;
		SDL_GPUGraphicsPipelineCreateInfo info{};
		info.vertex_shader = vertex;
		info.fragment_shader = fragment;
		info.vertex_input_state.vertex_buffer_descriptions = &bufferDescription;
		info.vertex_input_state.num_vertex_buffers = 1;
		info.vertex_input_state.vertex_attributes = &attribute;
		info.vertex_input_state.num_vertex_attributes = 1;
		info.primitive_type = SDL_GPU_PRIMITIVETYPE_LINELIST;
		info.target_info.color_target_descriptions = &colorTarget;
		info.target_info.num_color_targets = 1;
		info.target_info.has_depth_stencil_target = true;
		info.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
		colliderDebugPipeline = CreatePipeline(gpuDevice, info);
	}

	namespace {
		std::string MaterialBlendShader(const Material& material) {
			if (!AlignedPath(material.baseTexturePath)) return {};
			Texture texture(material.baseTexturePath);
			const auto* image = TextureAccess::Data(texture);
			return image ? materialBlendPreamble + image->blendSource : std::string{};
		}

		const char* lightingShaderSource = R"(
		struct SceneLight { float4 positionRange; float4 directionType; float4 colorIntensity; float4 shape; uint4 flags; };
		struct ShadowView { float4x4 transform; float4 parameters; uint4 layers; };
		struct LightTerm { float3 direction; float attenuation; float distance; };
		struct SurfaceTerm { float3 diffuse; float3 specular; };
		float3 DiffuseColor(float3 albedo, float metallic) {
			float3 f0 = float3(0.04, 0.04, 0.04) * (1.0 - metallic) + albedo * metallic;
			return (1.0 - f0) * (1.0 - metallic) * albedo;
		}
		LightTerm EvaluateLightTerm(SceneLight light, float3 position) {
			LightTerm term;
			float3 delta = light.positionRange.xyz - position;
			term.distance = length(delta);
			term.direction = light.directionType.w < 0.5 ? -light.directionType.xyz : delta / max(term.distance, 1e-6);
			term.attenuation = 1.0;
			if (light.directionType.w >= 0.5) {
				float ratio = term.distance / light.positionRange.w;
				float fade = saturate(1.0 - ratio * ratio * ratio * ratio);
				term.attenuation = fade * fade / max(term.distance * term.distance, max(light.shape.x * light.shape.x, 0.0001));
				if (light.directionType.w > 1.5) {
					float cosine = dot(light.directionType.xyz, -term.direction);
					term.attenuation *= light.shape.y > light.shape.z ? smoothstep(light.shape.z, light.shape.y, cosine) : step(light.shape.z, cosine);
				}
			}
			return term;
		}
		SurfaceTerm EvaluateSurface(float3 normal, float3 view, float3 direction, float3 albedo, float roughness, float metallic) {
			SurfaceTerm term;
			float nl = saturate(dot(normal, direction));
			float nv = max(dot(normal, view), 0.00001);
			float3 halfway = direction + view;
			halfway *= rsqrt(max(dot(halfway, halfway), 1e-12));
			float nh = saturate(dot(normal, halfway));
			float vh = saturate(dot(view, halfway));
			float alpha = roughness * roughness;
			float a2 = alpha * alpha;
			float denominator = nh * nh * (a2 - 1.0) + 1.0;
			float distribution = a2 / max(3.14159265359 * denominator * denominator, 1e-12);
			float visibility = 1.0 / max((nv + sqrt(a2 + (1.0 - a2) * nv * nv)) * (nl + sqrt(a2 + (1.0 - a2) * nl * nl)), 1e-8);
			float3 f0 = float3(0.04, 0.04, 0.04) * (1.0 - metallic) + albedo * metallic;
			float3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
			term.diffuse = DiffuseColor(albedo, metallic) * (0.31830988618 * nl);
			term.specular = fresnel * (distribution * visibility * nl);
			return term;
		}
		float ShadowCompare(SHADOW_MAP map, SHADOW_SAMPLER shadowSampler, ShadowView shadowView, float3 position, uint layer) {
			if (layer == 0xFFFFFFFFu) return 1.0;
			float4 clip = LIGHT_MUL(shadowView.transform, float4(position, 1.0));
			if (clip.w <= 0.0) return 1.0;
			float3 projected = clip.xyz / clip.w;
			float2 uv = float2(projected.x * 0.5 + 0.5, 0.5 - projected.y * 0.5);
			if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 || projected.z > 1.0) return 1.0;
			float texel = shadowView.parameters.y;
			float depth = projected.z;
			return (SHADOW_TAP(map, shadowSampler, uv + float2(-0.5, -0.5) * texel, layer, depth) + SHADOW_TAP(map, shadowSampler, uv + float2(0.5, -0.5) * texel, layer, depth) + SHADOW_TAP(map, shadowSampler, uv + float2(-0.5, 0.5) * texel, layer, depth) + SHADOW_TAP(map, shadowSampler, uv + float2(0.5, 0.5) * texel, layer, depth)) * 0.25;
		}
		float3 DirectLighting(LIGHT_BUFFER(SceneLight) lights, LIGHT_BUFFER(uint) tiles, LIGHT_BUFFER(ShadowView) views, SHADOW_MAP cascadeMap, SHADOW_MAP localMap, SHADOW_SAMPLER shadowSampler, uint tileOffset, uint lightCount, bool tiled, float3 position, float3 normal, float3 geometricNormal, float3 view, float3 albedo, float roughness, float metallic, bool baked, float4 shadowMask, float3 cameraPosition, float3 cameraForward) {
			float3 result = float3(0.0, 0.0, 0.0);
			for (uint entry = 0u; entry < lightCount; ++entry) {
				SceneLight light = lights[tiled ? tiles[tileOffset + entry] : entry];
				bool bakedLight = baked && light.flags.x != 0u;
				bool shadowed = light.shape.w > 0.5;
				if (bakedLight && shadowed && light.flags.z > 3u) continue;
				LightTerm term = EvaluateLightTerm(light, position);
				if (term.attenuation <= 0.0 || dot(normal, term.direction) <= 0.0) continue;
				float staticVisibility = bakedLight && shadowed ? shadowMask[min(light.flags.z, 3u)] : 1.0;
				float dynamicVisibility = 1.0;
				if (shadowed && light.flags.y != 0xFFFFFFFFu) {
					bool directional = light.directionType.w < 0.5;
					uint viewIndex = light.flags.y;
					float scale = term.distance;
					bool active = true;
					if (directional) {
						float depth = dot(position - cameraPosition, cameraForward);
						uint last = light.flags.y + light.flags.w - 1u;
						scale = 1.0;
						viewIndex = last;
						for (uint cascade = light.flags.y; cascade < last; ++cascade) {
							if (depth < views[cascade].parameters.z) {
								viewIndex = cascade;
								break;
							}
						}
						active = depth < views[last].parameters.z;
					}
					else if (light.directionType.w < 1.5) {
						float3 offset = position - light.positionRange.xyz;
						float3 magnitude = abs(offset);
						viewIndex += magnitude.x >= magnitude.y && magnitude.x >= magnitude.z ? (offset.x >= 0.0 ? 0u : 1u) : magnitude.y >= magnitude.z ? (offset.y >= 0.0 ? 2u : 3u) : (offset.z >= 0.0 ? 4u : 5u);
					}
					if (active) {
						ShadowView shadowView = views[viewIndex];
						float3 shadowPosition = position + geometricNormal * (shadowView.parameters.x * scale * shadowView.parameters.w);
						if (directional) {
							if (!bakedLight) staticVisibility = ShadowCompare(cascadeMap, shadowSampler, shadowView, shadowPosition, shadowView.layers.x);
							dynamicVisibility = ShadowCompare(cascadeMap, shadowSampler, shadowView, shadowPosition, shadowView.layers.y);
						}
						else {
							if (!bakedLight) staticVisibility = ShadowCompare(localMap, shadowSampler, shadowView, shadowPosition, shadowView.layers.x);
							dynamicVisibility = ShadowCompare(localMap, shadowSampler, shadowView, shadowPosition, shadowView.layers.y);
						}
					}
				}
				SurfaceTerm surface = EvaluateSurface(normal, view, term.direction, albedo, roughness, metallic);
				float3 radiance = light.colorIntensity.rgb * (light.colorIntensity.w * term.attenuation);
				float visibility = staticVisibility * dynamicVisibility;
				result += radiance * (bakedLight ? surface.specular * visibility + surface.diffuse * (visibility - staticVisibility) : (surface.diffuse + surface.specular) * visibility);
			}
			return result;
		}
		)";

		SDL_GPUShader* AcquireStage(StageKind kind, const GpuMeshMaterial& gpu) {
			const auto& material = *gpu.cachedMaterial;
			const bool mainVertex = kind == StageKind::MainVertex, mainFragment = kind == StageKind::MainFragment, shadowFragment = kind == StageKind::ShadowFragment;
			const bool vertex = mainVertex;
			const int mode = vertex ? gpu.mode : 0;
			const bool masked = (mainFragment && !material.transparent) || shadowFragment ? gpu.preparedMasked : false;
			const bool normalInterface = mainVertex && !material.fragmentNormalSource.empty();
			const std::string_view vertexSource = vertex ? std::string_view(material.vertexModifierSource) : std::string_view{};
			const std::string_view normalSource = mainFragment ? std::string_view(material.fragmentNormalSource) : std::string_view{};
			const std::string_view surfaceSource = mainFragment ? std::string_view(material.depthSurfaceSource) : std::string_view{};
			const std::string blendSource = MaterialBlendShader(material);
			const auto lookup = std::make_tuple(kind, mode, masked, normalInterface, vertexSource, normalSource, surfaceSource, std::string_view(blendSource));
			if (auto found = stageCache.find(lookup); found != stageCache.end()) return found->second;
			std::string source;
			Uint32 samplers = 0, uniforms = 0, storageBuffers = 0;
			if (vertex) {
				source = "#define MATERIAL_VERTEX 1\n";
				source += mode == 1 ? "#define INSTANCED 1\n" : mode == 2 ? "#define SKINNED 1\n" : "";
				if (!vertexSource.empty()) source += "#define CUSTOM_MODIFIER 1\n";
				if (normalInterface) source += "#define CUSTOM_FRAGMENT_NORMAL 1\n";
				if (!blendSource.empty()) source += blendSource;
				source += materialShaderDefaults;
				source += deformationShaderSource;
				source += vertexSource;
				source += vertexShaderSource.substr(deformationShaderSource.size());
				samplers = 2; uniforms = 1; storageBuffers = mode == 2 ? 1 : 0;
			}
			else if (mainFragment) {
				source = masked ? "#define ALPHA_MASKED 1\n" : "#define ALPHA_MASKED 0\n";
				if (!normalSource.empty()) source += "#define CUSTOM_FRAGMENT_NORMAL 1\n";
				if (!surfaceSource.empty()) source += "#define CUSTOM_DEPTH_SURFACE 1\n";
				samplers = surfaceSource.empty() ? 9 : 11;
				source += "#define LIGHT_BUFFER_SLOT " + std::to_string(samplers) + "\n#define LIGHT_TILE_SLOT " + std::to_string(samplers + 1) + "\n#define SHADOW_VIEW_SLOT " + std::to_string(samplers + 2) + "\n";
				source += materialShaderDefaults; source += fogCommonShaderSource; source += lightingShaderPrelude; source += lightingShaderSource; source += blendSource; source += normalSource; source += surfaceSource;
				source += fragmentShaderSource.substr(fogCommonShaderSource.size());
				uniforms = 2; storageBuffers = 3;
			}
			else { source = std::string(masked ? "#define ALPHA_MASKED 1\n" : "#define ALPHA_MASKED 0\n") + materialShaderDefaults + blendSource + shadowFragmentShaderSource; samplers = masked ? 1 : 0; }
			SDL_GPUShader* shader = CreateShaderFromSource(gpuDevice, source.c_str(), vertex ? SDL_GPU_SHADERSTAGE_VERTEX : SDL_GPU_SHADERSTAGE_FRAGMENT, samplers, uniforms, storageBuffers);
			if (shader) stageCache.emplace(StageKey{kind, mode, masked, normalInterface, std::string(vertexSource), std::string(normalSource), std::string(surfaceSource), blendSource}, shader);
			return shader;
		}

		SDL_GPUGraphicsPipeline* ResolvePipeline(GpuMeshMaterial& gpu, MeshPass pass, bool cull) {
			if (!gpu.material->valid) return nullptr;
			const bool shadow = pass == MeshPass::CascadeShadow || pass == MeshPass::LocalShadow;
			const bool cullFaces = cull && !shadow;
			auto& slot = shadow ? gpu.shadowPipelines[pass == MeshPass::LocalShadow ? 1 : 0] : gpu.mainPipelines[cull ? 1 : 0];
			if (slot) return slot;
			if (!gpu.mainVertex) gpu.mainVertex = AcquireStage(StageKind::MainVertex, gpu);
			SDL_GPUShader* vertex = gpu.mainVertex;
			SDL_GPUShader* fragment = nullptr;
			if (shadow) fragment = AcquireStage(StageKind::ShadowFragment, gpu);
			else {
				if (!gpu.mainFragment) gpu.mainFragment = AcquireStage(StageKind::MainFragment, gpu);
				fragment = gpu.mainFragment;
			}
			if (!vertex || !fragment) { gpu.material->valid = false; return nullptr; }
			const PipelineKey key{vertex, fragment, gpu.mode, pass, cullFaces};
			if (auto found = pipelineCache.find(key); found != pipelineCache.end()) return slot = found->second;
			const auto& layout = GetMeshVertexLayouts()[gpu.mode];
			SDL_GPUColorTargetDescription color{};
			color.format = pipelineColorFormat;
			if (pass == MeshPass::Transparent) color.blend_state = PremultipliedAlphaBlendState();
			SDL_GPUGraphicsPipelineCreateInfo info{};
			info.vertex_shader = vertex; info.fragment_shader = fragment;
			info.vertex_input_state = {layout.buffers, layout.bufferCount, layout.attributes, layout.attributeCount};
			info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
			info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
			info.rasterizer_state.cull_mode = cullFaces ? SDL_GPU_CULLMODE_BACK : SDL_GPU_CULLMODE_NONE;
			info.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
			info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
			info.depth_stencil_state.enable_depth_test = true;
			info.depth_stencil_state.enable_depth_write = pass != MeshPass::Transparent;
			info.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_LESS;
			info.target_info.has_depth_stencil_target = true;
			info.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
			if (shadow) {
				info.rasterizer_state.enable_depth_bias = true;
				info.rasterizer_state.depth_bias_constant_factor = 1.0f;
				info.rasterizer_state.depth_bias_slope_factor = 2.0f;
				info.target_info.depth_stencil_format = shadowPools[pass == MeshPass::LocalShadow ? 1 : 0].format;
			}
			else {
				info.target_info.num_color_targets = 1;
				info.target_info.color_target_descriptions = &color;
			}
			SDL_GPUGraphicsPipeline* pipeline = CreatePipeline(gpuDevice, info);
			if (!pipeline) {
				gpu.material->valid = false;
				return nullptr;
			}
			pipelineCache.emplace(key, pipeline);
			return slot = pipeline;
		}

		ObjectUniforms PrepareObjectUniforms(const RenderItem& item, const GpuMeshMaterial& material, const Matrix4& mvp, float frameTime) {
			ObjectUniforms uniforms{};
			std::memcpy(uniforms.mvp, mvp.values, sizeof(uniforms.mvp));
			std::memcpy(uniforms.model, item.state->model.values, sizeof(uniforms.model));
			std::memcpy(uniforms.normal, item.state->normal.values, sizeof(uniforms.normal));
			uniforms.displacementParameters[0] = material.displacementScale;
			std::memcpy(uniforms.uvTransform, material.uv, sizeof(uniforms.uvTransform));
			uniforms.modifierTime[0] = frameTime;
			return uniforms;
		}

		void UploadStorage(StorageBuffer& storage, const void* data, std::size_t size) {
			if (size > std::numeric_limits<Uint32>::max() - 16) return;
			const auto* bytes = static_cast<const std::uint8_t*>(data);
			if (storage.buffer && storage.contents.size() == size && (!size || std::memcmp(storage.contents.data(), bytes, size) == 0)) return;
			std::array<std::uint8_t, 16> padding{};
			if (size && size < padding.size()) std::memcpy(padding.data(), bytes, size);
			const Uint32 uploadSize = static_cast<Uint32>(std::max<std::size_t>(size, padding.size()));
			const void* source = size >= padding.size() ? data : padding.data();
			auto* previous = uploadSize <= storage.capacity ? storage.buffer : nullptr;
			auto* next = UploadBuffer(SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ, source, uploadSize, previous, &storage.transfer);
			if (!next) return;
			if (!previous) {
				ReleaseBuffer(gpuDevice, storage.buffer);
				storage.capacity = uploadSize;
			}
			storage.buffer = next;
			storage.contents.assign(bytes, bytes + size);
		}

		void ReleaseStorage(StorageBuffer& storage) {
			ReleaseBuffer(gpuDevice, storage.buffer);
			if (storage.transfer.buffer) ReleaseTransferBuffer(gpuDevice, storage.transfer.buffer);
			storage = {};
		}

		struct FrameLight {
			const Light* light = nullptr;
			RayTracing::TraceLight record{};
			float priority = 0.0f;
		};

		struct ShadowPlan {
			const Light* light = nullptr;
			Bounds bounds{};
			std::size_t pool = 0;
			Matrix4 matrix{};
			Culling::PlaneSet volume;
			ShadowCache* cache = nullptr;
			bool dynamic = false;
			Uint32 dynamicLayer = noShadowLayer;
			std::size_t view = 0;
			std::size_t staticFirst = 0, staticCount = 0, dynamicFirst = 0, dynamicCount = 0;
		};

		std::vector<FrameLight> frameLights;
		std::vector<ShadowPlan> shadowPlans;
		std::vector<const RenderItem*> staticCasters, dynamicCasters, shadowDrawList, lightStaticCasters, lightDynamicCasters;
		std::vector<Bounds> unbakedReceivers;
		const Vector3 cubeDirections[6] = {{1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f}};
		const Vector3 cubeRights[6] = {{0.0f, 0.0f, -1.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
		const Vector3 cubeUps[6] = {{0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};

		void ClearShadowCaches() {
			for (auto& pool : shadowPools) std::fill(pool.owners.begin(), pool.owners.end(), nullptr);
			shadowCaches.clear();
			staticShadowChanges.clear();
			staticShadowReset = true;
		}

		void EraseShadowCaches(const Light* light) {
			for (auto entry = shadowCaches.lower_bound({light, std::numeric_limits<int>::min()}); entry != shadowCaches.end() && entry->first.first == light;) {
				auto& pool = shadowPools[entry->second.pool];
				if (entry->second.layer < pool.owners.size() && pool.owners[entry->second.layer] == &entry->second) pool.owners[entry->second.layer] = nullptr;
				entry = shadowCaches.erase(entry);
			}
		}

		void InvalidateShadowCaches() {
			for (auto& [key, cache] : shadowCaches) {
				if (!cache.valid) continue;
				if (staticShadowReset) cache.valid = false;
				else for (const auto& bounds : staticShadowChanges) {
					if (!Overlaps(cache.volume, bounds)) continue;
					cache.valid = false;
					break;
				}
			}
			staticShadowReset = false;
			staticShadowChanges.clear();
		}

		bool ResizeShadowPool(ShadowPool& pool, Uint32 capacity) {
			SDL_GPUTextureCreateInfo info{};
			info.type = SDL_GPU_TEXTURETYPE_2D_ARRAY;
			info.format = pool.format;
			info.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
			info.width = info.height = pool.resolution;
			info.layer_count_or_depth = capacity;
			info.num_levels = 1;
			info.sample_count = SDL_GPU_SAMPLECOUNT_1;
			SDL_GPUTexture* texture = CreateTextureResource(gpuDevice, info);
			if (!texture) return false;
			if (pool.texture) ReleaseTexture(gpuDevice, pool.texture);
			for (auto* owner : pool.owners) if (owner) { owner->layer = noShadowLayer; owner->valid = false; }
			pool.texture = texture;
			pool.capacity = capacity;
			pool.owners.assign(capacity, nullptr);
			return true;
		}

		void AssignShadowLayers(std::size_t poolIndex) {
			auto& pool = shadowPools[poolIndex];
			Uint32 required = 0;
			for (const auto& plan : shadowPlans) if (plan.pool == poolIndex) required += (plan.cache ? 1u : 0u) + (plan.dynamic ? 1u : 0u);
			if (!required) return;
			if (required > pool.capacity && pool.capacity < pool.limit) {
				Uint32 capacity = 4;
				while (capacity < required && capacity < pool.limit) capacity *= 2;
				ResizeShadowPool(pool, std::min(capacity, pool.limit));
			}
			if (!pool.capacity) return;
			std::vector<std::uint8_t> reserved(pool.capacity, 0);
			for (const auto& plan : shadowPlans) if (plan.pool == poolIndex && plan.cache && plan.cache->layer < pool.capacity && pool.owners[plan.cache->layer] == plan.cache) reserved[plan.cache->layer] = 1;
			std::vector<Uint32> candidates;
			for (Uint32 layer = 0; layer < pool.capacity; ++layer) if (!reserved[layer] && !pool.owners[layer]) candidates.push_back(layer);
			const std::size_t freeCount = candidates.size();
			for (Uint32 layer = 0; layer < pool.capacity; ++layer) if (!reserved[layer] && pool.owners[layer]) candidates.push_back(layer);
			std::sort(candidates.begin() + freeCount, candidates.end(), [&](Uint32 a, Uint32 b) { return pool.owners[a]->frame < pool.owners[b]->frame; });
			std::size_t next = 0;
			auto take = [&]() {
				if (next >= candidates.size()) return noShadowLayer;
				const Uint32 layer = candidates[next++];
				if (auto* owner = pool.owners[layer]) {
					owner->layer = noShadowLayer;
					owner->valid = false;
				}
				pool.owners[layer] = nullptr;
				return layer;
			};
			for (auto& plan : shadowPlans) {
				if (plan.pool != poolIndex) continue;
				if (plan.cache && (plan.cache->layer >= pool.capacity || pool.owners[plan.cache->layer] != plan.cache)) {
					plan.cache->layer = take();
					plan.cache->valid = false;
					if (plan.cache->layer != noShadowLayer) pool.owners[plan.cache->layer] = plan.cache;
				}
				if (plan.dynamic) plan.dynamicLayer = take();
			}
		}

		Matrix4 OrthographicShadow(const Vector3& right, const Vector3& up, const Vector3& direction, float centerX, float centerY, float extent, float nearDepth, float farDepth) {
			Matrix4 matrix{};
			const float depthRange = std::max(farDepth - nearDepth, 0.01f);
			matrix.values[0] = right.x / extent; matrix.values[4] = right.y / extent; matrix.values[8] = right.z / extent; matrix.values[12] = -centerX / extent;
			matrix.values[1] = up.x / extent; matrix.values[5] = up.y / extent; matrix.values[9] = up.z / extent; matrix.values[13] = -centerY / extent;
			matrix.values[2] = direction.x / depthRange; matrix.values[6] = direction.y / depthRange; matrix.values[10] = direction.z / depthRange; matrix.values[14] = -nearDepth / depthRange;
			matrix.values[15] = 1.0f;
			return matrix;
		}

		Culling::PlaneSet PerspectiveVolume(const Vector3& position, const Vector3& right, const Vector3& up, const Vector3& forward, float tangent, float range) {
			Culling::PlaneSet volume;
			const Vector3 normals[4] = {Subtract(Scale(forward, tangent), right), Add(Scale(forward, tangent), right), Subtract(Scale(forward, tangent), up), Add(Scale(forward, tangent), up)};
			for (const auto& normal : normals) volume.Append(normal, -Dot(normal, position));
			volume.Append(Scale(forward, -1.0f), Dot(forward, position) + range);
			return volume;
		}

		bool AnyOverlap(const std::vector<const RenderItem*>& items, const Culling::PlaneSet& volume) {
			for (const auto* item : items) if (volume.Overlaps(item->state->bounds)) return true;
			return false;
		}

		bool AnyOverlap(const std::vector<Bounds>& bounds, const Vector3& center, float radius) {
			for (const auto& value : bounds) if (IntersectsSphere(value, center, radius)) return true;
			return false;
		}

		void AddShadowPlan(const Light* light, int slot, std::size_t pool, const Matrix4& matrix, const Culling::PlaneSet& volume, bool needsStatic, bool needsDynamic, const Bounds& cacheVolume, const float (&parameters)[4]) {
			ShadowPlan plan;
			plan.light = light;
			plan.bounds = cacheVolume;
			plan.pool = pool;
			plan.matrix = matrix;
			plan.volume = volume;
			plan.dynamic = needsDynamic && AnyOverlap(dynamicCasters, volume);
			plan.view = shadowViews.size();
			if (needsStatic) {
				auto& cache = shadowCaches[{light, slot}];
				if (cache.pool != pool) {
					auto& previous = shadowPools[cache.pool];
					if (cache.layer < previous.owners.size() && previous.owners[cache.layer] == &cache) previous.owners[cache.layer] = nullptr;
					cache.layer = noShadowLayer;
				}
				if (std::memcmp(cache.matrix.values, matrix.values, sizeof(matrix.values)) || cache.pool != pool) cache.valid = false;
				cache.pool = pool;
				cache.matrix = matrix;
				cache.volume = cacheVolume;
				cache.frame = shadowFrame;
				plan.cache = &cache;
			}
			ShadowViewData view{};
			std::memcpy(view.matrix, matrix.values, sizeof(view.matrix));
			std::memcpy(view.parameters, parameters, sizeof(view.parameters));
			view.layers[0] = view.layers[1] = noShadowLayer;
			shadowViews.push_back(view);
			shadowPlans.push_back(plan);
		}

		void PrepareShadowPlans(const Culling::Frustum& frustum, float nearClip) {
			shadowPlans.clear();
			shadowViews.clear();
			for (auto& entry : frameLights) {
				auto& record = entry.record;
				if (record.shape[3] <= 0.5f) continue;
				const bool baked = record.flags[0] != 0;
				const float bias = 1.0f + 10.0f * (std::isfinite(entry.light->shadowBias) ? std::clamp(entry.light->shadowBias, 0.0f, 1.0f) : 0.0f);
				const Vector3 position{record.positionRange[0], record.positionRange[1], record.positionRange[2]};
				const Vector3 direction{record.directionType[0], record.directionType[1], record.directionType[2]};
				const float range = record.positionRange[3];
				const std::size_t firstView = shadowViews.size();
				if (record.directionType[3] < 0.5f) {
					const bool needsStatic = !baked || !unbakedReceivers.empty();
					if (!needsStatic && dynamicCasters.empty()) continue;
					const Vector3 reference = std::abs(direction.z) > 0.99f ? Vector3{1.0f, 0.0f, 0.0f} : Vector3{0.0f, 0.0f, 1.0f};
					const Vector3 right = Normalize(Cross(reference, direction));
					const Vector3 up = Cross(direction, right);
					const float farClip = std::max(frustum.farClip, nearClip * 2.0f);
					const float spread = frustum.tanHalfFov * std::sqrt(1.0f + frustum.aspectRatio * frustum.aspectRatio);
					float splitNear = nearClip;
					for (Uint32 cascade = 0; cascade < cascadeCount; ++cascade) {
						const float fraction = static_cast<float>(cascade + 1) / cascadeCount;
						const float splitFar = 0.75f * nearClip * std::pow(farClip / nearClip, fraction) + 0.25f * (nearClip + (farClip - nearClip) * fraction);
						const float centerDistance = std::min((splitFar + splitNear) * 0.5f * (1.0f + spread * spread), splitFar);
						const float radius = std::ceil(std::sqrt((splitFar - centerDistance) * (splitFar - centerDistance) + splitFar * spread * splitFar * spread) * 16.0f) / 16.0f;
						const float extent = radius * 1.25f;
						const float texel = 2.0f * extent / shadowPools[0].resolution;
						const float step = std::max(texel, std::floor(radius * 0.25f / texel) * texel);
						const Vector3 center = Add(frustum.position, Scale(frustum.forward, centerDistance));
						const float centerX = std::round(Dot(right, center) / step) * step;
						const float centerY = std::round(Dot(up, center) / step) * step;
						const float centerZ = std::round(Dot(direction, center) / step) * step;
						const Matrix4 matrix = OrthographicShadow(right, up, direction, centerX, centerY, extent, centerZ - extent, centerZ + extent);
						Culling::PlaneSet volume;
						volume.Append(right, extent - centerX);
						volume.Append(Scale(right, -1.0f), extent + centerX);
						volume.Append(up, extent - centerY);
						volume.Append(Scale(up, -1.0f), extent + centerY);
						volume.Append(Scale(direction, -1.0f), centerZ + extent);
						const float parameters[4] = {texel, 1.0f / shadowPools[0].resolution, splitFar, bias};
						const Vector3 cascadeCenter = Add(Add(Scale(right, centerX), Scale(up, centerY)), Scale(direction, centerZ));
						const Vector3 cascadeExtent{extent * (std::abs(right.x) + std::abs(up.x) + std::abs(direction.x)), extent * (std::abs(right.y) + std::abs(up.y) + std::abs(direction.y)), extent * (std::abs(right.z) + std::abs(up.z) + std::abs(direction.z))};
						AddShadowPlan(entry.light, static_cast<int>(cascade), 0, matrix, volume, needsStatic, true, {Subtract(cascadeCenter, cascadeExtent), Add(cascadeCenter, cascadeExtent)}, parameters);
						splitNear = splitFar;
					}
					record.flags[3] = cascadeCount;
				}
				else {
					const Bounds sphere{Subtract(position, {range, range, range}), Add(position, {range, range, range})};
					const bool needsStatic = !baked || AnyOverlap(unbakedReceivers, position, range);
					bool needsDynamic = false;
					for (const auto* item : dynamicCasters) if (IntersectsSphere(item->state->bounds, position, range)) { needsDynamic = true; break; }
					if (!needsStatic && !needsDynamic) continue;
					const float nearPlane = std::clamp(range * 0.005f, 0.02f, 0.5f);
					if (record.directionType[3] < 1.5f) {
						const float tangent = 1.02f;
						const Matrix4 projection = PerspectiveFromTangent(tangent, 1.0f, nearPlane, range);
						const float parameters[4] = {2.0f * tangent / shadowPools[1].resolution, 1.0f / shadowPools[1].resolution, 0.0f, bias};
						for (int face = 0; face < 6; ++face) {
							const Matrix4 matrix = Multiply(projection, ViewAxes(position, cubeRights[face], cubeUps[face], cubeDirections[face]));
							AddShadowPlan(entry.light, face, 1, matrix, PerspectiveVolume(position, cubeRights[face], cubeUps[face], cubeDirections[face], tangent, range), needsStatic, needsDynamic, sphere, parameters);
						}
						record.flags[3] = 6;
					}
					else {
						const float tangent = std::tan(std::min(std::acos(std::clamp(record.shape[2], -1.0f, 1.0f)), 80.0f * Math::degreesToRadians)) * 1.05f;
						const Vector3 reference = std::abs(direction.z) > 0.99f ? Vector3{1.0f, 0.0f, 0.0f} : Vector3{0.0f, 0.0f, 1.0f};
						const Vector3 right = Normalize(Cross(reference, direction));
						const Vector3 up = Cross(direction, right);
						const Matrix4 matrix = Multiply(PerspectiveFromTangent(tangent, 1.0f, nearPlane, range), ViewAxes(position, right, up, direction));
						const float parameters[4] = {2.0f * tangent / shadowPools[1].resolution, 1.0f / shadowPools[1].resolution, 0.0f, bias};
						AddShadowPlan(entry.light, 0, 1, matrix, PerspectiveVolume(position, right, up, direction, tangent, range), needsStatic, needsDynamic, sphere, parameters);
						record.flags[3] = 1;
					}
				}
				record.flags[1] = static_cast<Uint32>(firstView);
			}
			AssignShadowLayers(0);
			AssignShadowLayers(1);
			shadowDrawList.clear();
			const Light* filteredLight = nullptr;
			for (auto& plan : shadowPlans) {
				if (plan.pool && plan.light != filteredLight) {
					filteredLight = plan.light;
					lightStaticCasters.clear();
					lightDynamicCasters.clear();
					for (const auto* item : staticCasters) if (Overlaps(item->state->bounds, plan.bounds)) lightStaticCasters.push_back(item);
					for (const auto* item : dynamicCasters) if (Overlaps(item->state->bounds, plan.bounds)) lightDynamicCasters.push_back(item);
				}
				const auto& statics = plan.pool ? lightStaticCasters : staticCasters;
				const auto& dynamics = plan.pool ? lightDynamicCasters : dynamicCasters;
				auto& view = shadowViews[plan.view];
				if (plan.cache && plan.cache->layer != noShadowLayer) {
					view.layers[0] = plan.cache->layer;
					if (!plan.cache->valid) {
						plan.staticFirst = shadowDrawList.size();
						for (const auto* item : statics) if (plan.volume.Overlaps(item->state->bounds)) shadowDrawList.push_back(item);
						plan.staticCount = shadowDrawList.size() - plan.staticFirst;
					}
				}
				if (plan.dynamicLayer != noShadowLayer) {
					view.layers[1] = plan.dynamicLayer;
					plan.dynamicFirst = shadowDrawList.size();
					for (const auto* item : dynamics) if (plan.volume.Overlaps(item->state->bounds)) shadowDrawList.push_back(item);
					plan.dynamicCount = shadowDrawList.size() - plan.dynamicFirst;
				}
			}
		}

		void CollectLights(Scene& scene, const Culling::Frustum& frustum) {
			frameLights.clear();
			for (const auto& owned : scene.Objects()) {
				Object* object = owned.get();
				if (object->deleteRequested || !object->initializedForApp) continue;
				const auto* light = object->GetComponent<Light>();
				if (!light) continue;
				FrameLight entry;
				entry.light = light;
				if (!PrepareTraceLight(*object, *light, entry.record)) continue;
				auto& record = entry.record;
				if (record.directionType[3] >= 0.5f) {
					const Vector3 position{record.positionRange[0], record.positionRange[1], record.positionRange[2]};
					const float range = record.positionRange[3];
					if (!Culling::IsVisible({Subtract(position, {range, range, range}), Add(position, {range, range, range})}, frustum)) continue;
					entry.priority = std::max(Length(Subtract(position, frustum.position)) - range, 0.0f) / range;
				}
				else entry.priority = -1.0f;
				const int channel = scene.LightingChannel(object);
				record.flags[0] = channel >= -1 ? 1u : 0u;
				record.flags[1] = noShadowLayer;
				record.flags[2] = channel >= 0 ? static_cast<Uint32>(channel) : noShadowLayer;
				record.flags[3] = 0;
				frameLights.push_back(entry);
			}
			std::stable_sort(frameLights.begin(), frameLights.end(), [](const FrameLight& a, const FrameLight& b) { return a.priority < b.priority; });
		}

		void PrepareLighting(Scene& scene, const Culling::Frustum& frustum, float nearClip) {
			lightRecords.clear();
			shadowPlans.clear();
			shadowViews.clear();
			shadowDrawList.clear();
			staticCasters.clear();
			dynamicCasters.clear();
			unbakedReceivers.clear();
			++shadowFrame;
			InvalidateShadowCaches();
			if (!scene.activeCamera || !scene.activeCamera->owner) {
				frameLights.clear();
				return;
			}
			CollectLights(scene, frustum);
			const Uint32 shadowResolution = static_cast<Uint32>(std::clamp(scene.shadowResolution, 256, 8192));
			for (auto& pool : shadowPools) {
				if (pool.resolution == shadowResolution) continue;
				const Uint32 previous = pool.resolution;
				pool.resolution = shadowResolution;
				if (pool.capacity && !ResizeShadowPool(pool, pool.capacity)) pool.resolution = previous;
			}
			bool shadows = false;
			for (const auto& entry : frameLights) shadows = shadows || entry.record.shape[3] > 0.5f;
			if (shadows) {
				for (const auto* item : renderItems) {
					if (!item->state->mesh->castShadows) continue;
					const auto& material = item->state->mesh->GetMaterial(item->materialIndex);
					if (material.transparent) continue;
					(item->state->staticCaster && material.vertexModifierSource.empty() ? staticCasters : dynamicCasters).push_back(item);
				}
				for (const auto* item : visibleItems) {
					const auto& material = item->state->mesh->GetMaterial(item->materialIndex);
					if (material.unlit) continue;
					if (!item->state->gpu->lightingTexture || !item->state->mesh->cullBackfaces) unbakedReceivers.push_back(item->state->bounds);
				}
				PrepareShadowPlans(frustum, nearClip);
				for (const auto* item : shadowDrawList) PrepareGpuDraw(*item->state, renderGeneration);
			}
			lightRecords.reserve(frameLights.size());
			for (const auto& entry : frameLights) lightRecords.push_back(entry.record);
			UploadStorage(lightStorage, lightRecords.data(), lightRecords.size() * sizeof(RayTracing::TraceLight));
			UploadStorage(shadowViewStorage, shadowViews.data(), shadowViews.size() * sizeof(ShadowViewData));
		}

		void PrepareLightTiles(const Culling::Frustum& camera, Uint32 width, Uint32 height, FrameUniforms& frame) {
			const Uint32 columns = (width + lightTileSize - 1) / lightTileSize, rows = (height + lightTileSize - 1) / lightTileSize;
			frame.lightTiles[0] = columns;
			frame.lightTiles[1] = rows;
			frame.lightTiles[2] = 0;
			frame.lightTiles[3] = lightTileSize;
			const std::size_t tiles = static_cast<std::size_t>(columns) * rows;
			if (lightRecords.empty() || !tiles || !std::isfinite(camera.tanHalfFov) || !std::isfinite(camera.aspectRatio) || camera.tanHalfFov <= 0.0f || camera.aspectRatio <= 0.0f) return;
			std::vector<std::array<int, 4>> rectangles(lightRecords.size());
			tileData.assign(tiles * 2, 0);
			for (std::size_t index = 0; index < lightRecords.size(); ++index) {
				const auto& light = lightRecords[index];
				int left = 0, top = 0, right = static_cast<int>(columns) - 1, bottom = static_cast<int>(rows) - 1;
				if (light.directionType[3] >= 0.5f) {
					const auto offset = Subtract({light.positionRange[0], light.positionRange[1], light.positionRange[2]}, camera.position);
					const float depth = Dot(offset, camera.forward), radius = light.positionRange[3];
					if (depth > radius) {
						const float x = Dot(offset, camera.right), y = Dot(offset, camera.up);
						const float nearDepth = depth - radius, farDepth = depth + radius;
						const float minimumX = std::min((x - radius) / nearDepth, (x - radius) / farDepth) / (camera.tanHalfFov * camera.aspectRatio);
						const float maximumX = std::max((x + radius) / nearDepth, (x + radius) / farDepth) / (camera.tanHalfFov * camera.aspectRatio);
						const float minimumY = std::min((y - radius) / nearDepth, (y - radius) / farDepth) / camera.tanHalfFov;
						const float maximumY = std::max((y + radius) / nearDepth, (y + radius) / farDepth) / camera.tanHalfFov;
						if (std::isfinite(minimumX) && std::isfinite(maximumX) && std::isfinite(minimumY) && std::isfinite(maximumY)) {
							left = static_cast<int>(std::floor((std::clamp(minimumX, -1.0f, 1.0f) * 0.5f + 0.5f) * width / lightTileSize)) - 1;
							right = static_cast<int>(std::floor((std::clamp(maximumX, -1.0f, 1.0f) * 0.5f + 0.5f) * width / lightTileSize)) + 1;
							top = static_cast<int>(std::floor((0.5f - std::clamp(maximumY, -1.0f, 1.0f) * 0.5f) * height / lightTileSize)) - 1;
							bottom = static_cast<int>(std::floor((0.5f - std::clamp(minimumY, -1.0f, 1.0f) * 0.5f) * height / lightTileSize)) + 1;
						}
					}
				}
				left = std::max(left, 0); top = std::max(top, 0);
				right = std::min(right, static_cast<int>(columns) - 1); bottom = std::min(bottom, static_cast<int>(rows) - 1);
				rectangles[index] = {left, top, right, bottom};
				for (int y = top; y <= bottom; ++y) for (int x = left; x <= right; ++x) ++tileData[(static_cast<std::size_t>(y) * columns + x) * 2 + 1];
			}
			std::size_t offset = tiles * 2;
			for (std::size_t tile = 0; tile < tiles; ++tile) {
				tileData[tile * 2] = static_cast<Uint32>(offset);
				offset += tileData[tile * 2 + 1];
				tileData[tile * 2 + 1] = 0;
			}
			if (offset > std::numeric_limits<Uint32>::max() / sizeof(Uint32)) return;
			tileData.resize(offset);
			for (std::size_t index = 0; index < lightRecords.size(); ++index) {
				const auto& rectangle = rectangles[index];
				for (int y = rectangle[1]; y <= rectangle[3]; ++y) for (int x = rectangle[0]; x <= rectangle[2]; ++x) {
					const std::size_t tile = static_cast<std::size_t>(y) * columns + x;
					tileData[tileData[tile * 2] + tileData[tile * 2 + 1]++] = static_cast<Uint32>(index);
				}
			}
			UploadStorage(tileStorage, tileData.data(), tileData.size() * sizeof(Uint32));
			frame.lightTiles[2] = tileStorage.contents.size() == tileData.size() * sizeof(Uint32) ? 1u : 0u;
		}

		void RenderShadowLayer(SDL_GPUCommandBuffer* commandBuffer, std::size_t poolIndex, Uint32 layer, const Matrix4& matrix, std::size_t first, std::size_t count, float frameTime) {
			auto& pool = shadowPools[poolIndex];
			if (!pool.texture || layer >= pool.capacity) return;
			SDL_GPUDepthStencilTargetInfo target{};
			target.texture = pool.texture;
			target.clear_depth = 1.0f;
			target.load_op = SDL_GPU_LOADOP_CLEAR;
			target.store_op = SDL_GPU_STOREOP_STORE;
			target.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
			target.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
			target.layer = static_cast<Uint8>(layer);
			SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(commandBuffer, nullptr, 0, &target);
			if (!pass) return;
			RenderPassOwner owner{pass};
			const MeshPass meshPass = poolIndex ? MeshPass::LocalShadow : MeshPass::CascadeShadow;
			SDL_GPUGraphicsPipeline* activePipeline = nullptr;
			GpuMaterial* activeMaterial = nullptr;
			BufferBindings buffers;
			for (std::size_t index = first; index < first + count; ++index) {
				const RenderItem& item = *shadowDrawList[index];
				if (!item.state->gpu || item.materialIndex >= item.state->gpu->materials.size()) continue;
				auto& material = item.state->gpu->materials[item.materialIndex];
				auto* pipeline = ResolvePipeline(material, meshPass, false);
				if (!pipeline || !item.state->gpu->vertexBuffer) continue;
				if (pipeline != activePipeline) {
					SDL_BindGPUGraphicsPipeline(pass, pipeline);
					activePipeline = pipeline;
				}
				const auto uniforms = PrepareObjectUniforms(item, material, Multiply(matrix, item.state->model), frameTime);
				SDL_PushGPUVertexUniformData(commandBuffer, 0, &uniforms, sizeof(uniforms));
				if (activeMaterial != material.material) {
					const SDL_GPUTextureSamplerBinding vertexBindings[] = {{material.material->textures[3], sampler}, {material.material->textures[4], sampler}};
					SDL_BindGPUVertexSamplers(pass, 0, vertexBindings, 2);
					if (material.preparedMasked) {
						const SDL_GPUTextureSamplerBinding fragmentBinding{material.material->textures[0], sampler};
						SDL_BindGPUFragmentSamplers(pass, 0, &fragmentBinding, 1);
					}
					activeMaterial = material.material;
				}
				buffers.Bind(pass, *item.state);
				SDL_DrawGPUIndexedPrimitives(pass, item.indexCount, item.state->mesh->instanced ? item.state->gpu->uploadedInstanceCount : 1, item.firstIndex, 0, 0);
				++drawCallCount;
			}
		}

		void RenderShadows(SDL_GPUCommandBuffer* commandBuffer, float frameTime) {
			for (auto& plan : shadowPlans) {
				if (plan.cache && plan.cache->layer != noShadowLayer && !plan.cache->valid) {
					RenderShadowLayer(commandBuffer, plan.pool, plan.cache->layer, plan.matrix, plan.staticFirst, plan.staticCount, frameTime);
					plan.cache->valid = true;
				}
				if (plan.dynamicLayer != noShadowLayer) RenderShadowLayer(commandBuffer, plan.pool, plan.dynamicLayer, plan.matrix, plan.dynamicFirst, plan.dynamicCount, frameTime);
			}
		}
	}

	bool Initialize(SDL_GPUDevice* device, SDL_Window* window) {
		gpuDevice = device;
		linearOutput = window && SDL_WindowSupportsGPUSwapchainComposition(device, window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR_LINEAR) && SDL_SetGPUSwapchainParameters(device, window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR_LINEAR, SDL_GPU_PRESENTMODE_VSYNC);
		pipelineColorFormat = window ? SDL_GetGPUSwapchainTextureFormat(gpuDevice, window) : SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
		const SDL_GPUTextureUsageFlags samplerUsage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
		fogDensityGridSupported = SDL_GPUTextureSupportsFormat(gpuDevice, SDL_GPU_TEXTUREFORMAT_R32_FLOAT, SDL_GPU_TEXTURETYPE_3D, samplerUsage);
		SDL_GPUSamplerCreateInfo fogSamplerInfo{};
		fogSamplerInfo.min_filter = SDL_GPU_FILTER_LINEAR;
		fogSamplerInfo.mag_filter = SDL_GPU_FILTER_LINEAR;
		fogSamplerInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
		fogSamplerInfo.address_mode_u = fogSamplerInfo.address_mode_v = fogSamplerInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
		fogSampler = CreateSampler(gpuDevice, fogSamplerInfo);
		SDL_GPUTextureCreateInfo emptyFogInfo{};
		emptyFogInfo.type = SDL_GPU_TEXTURETYPE_3D;
		emptyFogInfo.format = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
		emptyFogInfo.usage = samplerUsage;
		emptyFogInfo.width = emptyFogInfo.height = emptyFogInfo.layer_count_or_depth = emptyFogInfo.num_levels = 1;
		emptyFogInfo.sample_count = SDL_GPU_SAMPLECOUNT_1;
		emptyFogVolumeTexture = CreateTextureResource(gpuDevice, emptyFogInfo);
		const ShaderCode shader = PrepareShaderCode(fogComputeShaderSource.c_str(), L"cs_6_0");
		if (shader.bytes) {
			SDL_GPUComputePipelineCreateInfo computeInfo{};
			computeInfo.code_size = shader.size;
			computeInfo.code = shader.bytes;
			computeInfo.entrypoint = "main0";
			computeInfo.format = gpuBackend.shaderFormat;
			computeInfo.num_samplers = maxFogDensityInputs;
			computeInfo.num_readwrite_storage_textures = 1;
			computeInfo.num_uniform_buffers = 1;
			computeInfo.threadcount_x = 8;
			computeInfo.threadcount_y = 8;
			computeInfo.threadcount_z = 1;
			fogComputePipeline = SDL_CreateGPUComputePipeline(gpuDevice, &computeInfo);
		}
		PrepareFogBackgroundPipeline();
		volumetricFogSupported = fogComputePipeline && fogBackgroundPipeline && fogSampler && emptyFogVolumeTexture;
		if (!volumetricFogSupported) SDL_Log("Volumetric fog unavailable: %s", SDL_GetError());
		const std::uint8_t whitePixel[4] = {255, 255, 255, 255};
		whiteTexture = CreateTexture(gpuDevice, 1, 1, whitePixel);
		sampler = CreateMaterialSampler(0);
		SDL_GPUSamplerCreateInfo lightmapSamplerInfo{};
		lightmapSamplerInfo.min_filter = SDL_GPU_FILTER_LINEAR;
		lightmapSamplerInfo.mag_filter = SDL_GPU_FILTER_LINEAR;
		lightmapSamplerInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
		lightmapSamplerInfo.address_mode_u = lightmapSamplerInfo.address_mode_v = lightmapSamplerInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
		lightmapSampler = CreateSampler(gpuDevice, lightmapSamplerInfo);
		SDL_GPUSamplerCreateInfo reflectionSamplerInfo = lightmapSamplerInfo;
		reflectionSamplerInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
		reflectionSamplerInfo.max_lod = 1000.0f;
		reflectionSampler = CreateSampler(gpuDevice, reflectionSamplerInfo);
		emptyReflectionTexture = UploadReflectionCaptures({std::make_shared<ReflectionCapture>(ReflectionCapture{{}, {}, 1, 1, 0.0f, {}, std::vector<std::uint32_t>(6, 0u)})});
		SDL_GPUSamplerCreateInfo shadowSamplerInfo = lightmapSamplerInfo;
		shadowSamplerInfo.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
		shadowSamplerInfo.enable_compare = true;
		shadowSampler = CreateSampler(gpuDevice, shadowSamplerInfo);
		const SDL_GPUTextureUsageFlags shadowUsage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
		shadowPools[0].format = SDL_GPUTextureSupportsFormat(gpuDevice, SDL_GPU_TEXTUREFORMAT_D16_UNORM, SDL_GPU_TEXTURETYPE_2D_ARRAY, shadowUsage) ? SDL_GPU_TEXTUREFORMAT_D16_UNORM : SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
		shadowPools[0].resolution = 1024;
		shadowPools[0].limit = 16;
		shadowPools[1].format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
		shadowPools[1].resolution = 1024;
		shadowPools[1].limit = 64;
		SDL_GPUTextureCreateInfo emptyShadowInfo{};
		emptyShadowInfo.type = SDL_GPU_TEXTURETYPE_2D_ARRAY;
		emptyShadowInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
		emptyShadowInfo.usage = shadowUsage;
		emptyShadowInfo.width = emptyShadowInfo.height = emptyShadowInfo.layer_count_or_depth = emptyShadowInfo.num_levels = 1;
		emptyShadowInfo.sample_count = SDL_GPU_SAMPLECOUNT_1;
		emptyShadowTexture = CreateTextureResource(gpuDevice, emptyShadowInfo);
		UploadStorage(lightStorage, nullptr, 0);
		UploadStorage(tileStorage, nullptr, 0);
		UploadStorage(shadowViewStorage, nullptr, 0);
		return whiteTexture && sampler && lightmapSampler && shadowSampler && emptyShadowTexture;
	}

	static void ReleaseSceneResources() {
		renderItems.clear(); visibleItems.clear();
		while (!gpuMeshes.empty()) ReleaseMesh(gpuMeshes.begin()->first);
		ClearShadowCaches();
		frameLights.clear();
		shadowPlans.clear();
		shadowDrawList.clear();
		staticCasters.clear();
		dynamicCasters.clear();
		for (auto& [skeleton, gpuSkeleton] : gpuSkeletons) {
			ReleaseBuffer(gpuDevice, gpuSkeleton.poseBuffer);
			if (gpuSkeleton.poseTransfer.buffer) ReleaseTransferBuffer(gpuDevice, gpuSkeleton.poseTransfer.buffer);
		}
		gpuSkeletons.clear();
		meshBounds.clear();
		geometryBounds.clear();
		skinBounds.clear();
		meshSources.clear();
		meshEntries.clear();
		sceneTriangleCount = 0;
		dirtyCells.clear();
		staticBatches.clear();
		renderItems.clear();
		visibleItems.clear();
		batchCellSize = -1;
		pendingDirtyCells.clear();
	}

	std::filesystem::path LightingFile(const Scene& scene) { return ResourceDirectory() / "lighting" / (scene.name + ".sbl"); }

	void BakeLighting(Scene& scene) {
		if (scene.BakeLighting(LightingFile(scene))) return;
		std::error_code error;
		std::filesystem::remove(LightingFile(scene), error);
		SDL_Log("Baked lighting unavailable for this scene");
	}

	void PrepareScene(Scene& scene) {
		if (!scene.ValidateLighting()) scene.LoadLighting(LightingFile(scene));
		ReleaseSceneResources();
		UpdateSceneResources(scene);
		auto warm = [](Mesh& mesh) {
			for (auto& material : GetMesh(&mesh).materials) {
				ResolvePipeline(material, material.preparedTransparent ? MeshPass::Transparent : MeshPass::Opaque, mesh.cullBackfaces);
				if (!mesh.castShadows || material.preparedTransparent) continue;
				ResolvePipeline(material, MeshPass::CascadeShadow, false);
				ResolvePipeline(material, MeshPass::LocalShadow, false);
			}
		};
		for (const auto& batch : staticBatches) warm(batch->mesh);
		for (const auto& entry : meshEntries) if (!entry.source->batched) warm(*entry.source->mesh);
		renderItems.reserve(staticBatches.size() + meshEntries.size());
		FlushUploads();
	}

	static void RecordFrameStatistics() {
		frameSamples[frameSampleIndex] = Time::deltaTime * 1000.0f;
		frameSampleIndex = (frameSampleIndex + 1) % frameSamples.size();
		frameSampleCount = std::min(frameSampleCount + 1, frameSamples.size());
		fpsElapsed += Time::deltaTime;
		++fpsFrames;
		if (fpsElapsed < 0.5f) return;
		fpsString = std::to_string(static_cast<int>(std::lround(fpsFrames / fpsElapsed)));
		fpsElapsed = 0.0f;
		fpsFrames = 0;
		auto sorted = frameSamples;
		std::sort(sorted.begin(), sorted.begin() + frameSampleCount);
		medianFrameTime = (sorted[(frameSampleCount - 1) / 2] + sorted[frameSampleCount / 2]) * 0.5f;
		slowFrameTime = sorted[frameSampleCount - 1];
	}

	static auto SortDraws() {
		const auto transparent = std::partition(visibleItems.begin(), visibleItems.end(), [](const RenderItem* item) { return !item->state->mesh->GetMaterial(item->materialIndex).transparent; });
		std::sort(visibleItems.begin(), transparent, [](const RenderItem* left, const RenderItem* right) {
			if (left->state->depthBucket != right->state->depthBucket) return left->state->depthBucket < right->state->depthBucket;
			const auto* leftMaterial = left->state->gpu->materials[left->materialIndex].material;
			const auto* rightMaterial = right->state->gpu->materials[right->materialIndex].material;
			const int leftPipeline = left->state->gpu->materials[left->materialIndex].sortKey;
			const int rightPipeline = right->state->gpu->materials[right->materialIndex].sortKey;
			if (leftPipeline != rightPipeline) return leftPipeline < rightPipeline;
			if (leftMaterial != rightMaterial) return std::less<const GpuMaterial*>{}(leftMaterial, rightMaterial);
			return left->state->viewDepth < right->state->viewDepth;
		});
		std::sort(transparent, visibleItems.end(), [](const RenderItem* left, const RenderItem* right) { return left->state->viewDepth > right->state->viewDepth; });
		return transparent;
	}

	void ReleaseDeletedObjects(const Scene& scene) {
		for (const auto& object : scene.RetiredObjects()) {
			auto source = meshSources.find(object.get());
			if (source != meshSources.end()) {
				if (source->second.batched) pendingDirtyCells.insert(source->second.cells.begin(), source->second.cells.end());
				if (source->second.state.staticCaster) staticShadowChanges.push_back(source->second.state.bounds);
				ReleaseMesh(source->second.mesh);
				meshSources.erase(source);
			}
			if (auto* mesh = object->GetComponent<Mesh>()) ReleaseMesh(mesh);
			if (auto* light = object->GetComponent<Light>()) EraseShadowCaches(light);
			if (auto* skeleton = object->GetComponent<Skeleton>()) {
				auto found = gpuSkeletons.find(skeleton);
				if (found != gpuSkeletons.end()) {
					ReleaseBuffer(gpuDevice, found->second.poseBuffer);
					if (found->second.poseTransfer.buffer) ReleaseTransferBuffer(gpuDevice, found->second.poseTransfer.buffer);
					gpuSkeletons.erase(found);
				}
			}
		}
	}
	void Render(Scene& scene, SDL_GPUCommandBuffer* commandBuffer, SDL_GPUTexture* colorTarget, Uint32 width, Uint32 height) {
		if (!colorTarget || !width || !height) return;
		const int anisotropy = std::clamp(scene.anisotropy, 0, 16);
		if (anisotropy != samplerAnisotropy) {
			SDL_GPUSampler* nextSampler = CreateMaterialSampler(anisotropy);
			SDL_ReleaseGPUSampler(gpuDevice, sampler);
			sampler = nextSampler;
			samplerAnisotropy = anisotropy;
		}
		const Uint64 renderStart = SDL_GetTicksNS();
		UpdateSceneResources(scene);
		if (++renderGeneration == 0) {
			for (auto& [mesh, gpuMesh] : gpuMeshes) gpuMesh.renderGeneration = 0;
			for (auto& [object, source] : meshSources) { source.state.visibleGeneration = 0; source.state.gpuGeneration = 0; source.state.mvpGeneration = 0; }
			for (auto& batch : staticBatches) { batch->state.visibleGeneration = 0; batch->state.gpuGeneration = 0; batch->state.mvpGeneration = 0; }
			renderGeneration = 1;
		}
		const float frameTime = static_cast<float>(renderStart / 1000000000ull) + static_cast<float>(renderStart % 1000000000ull) / 1000000000.0f;
		cullingTimeNanoseconds = 0;
		drawCallCount = 0;
		RecordFrameStatistics();
		std::uint64_t visibleTriangles = 0;

		renderItems.clear();
		visibleItems.clear();
		Transform cameraTransform{};
		const float aspectRatio = static_cast<float>(width) / height;
		Culling::Frustum frustum{};
		if (scene.activeCamera && scene.activeCamera->owner) {
			cameraTransform = CameraWorldTransform(*scene.activeCamera);
			for (const auto& batch : staticBatches) {
				const auto& item = batch->draw;
				renderItems.push_back(&item);
			}
			for (const auto& entry : meshEntries) {
				const Object* object = entry.object;
				auto& source = *entry.source;
				Mesh* mesh = source.mesh;
				if (!mesh || mesh->data.vertices.empty() || mesh->data.indices.empty() || (mesh->instanced && mesh->instances.empty()) || source.batched) continue;
				Transform transform = object->transform;
				if (auto* body = source.body) {
					const float alpha = Time::interpolationAlpha;
					transform.position = {body->previousPosition.x + (transform.position.x - body->previousPosition.x) * alpha, body->previousPosition.y + (transform.position.y - body->previousPosition.y) * alpha, body->previousPosition.z + (transform.position.z - body->previousPosition.z) * alpha};
				}
				if (source.body || mesh->IsSkinned() || !source.drawReady) {
					const CellKey cell{scene.cellSize > 0 ? static_cast<int>(std::floor(transform.position.x / scene.cellSize)) : 0, scene.cellSize > 0 ? static_cast<int>(std::floor(transform.position.y / scene.cellSize)) : 0, scene.cellSize > 0 ? static_cast<int>(std::floor(transform.position.z / scene.cellSize)) : 0};
					source.draws.clear();
					if (source.state.staticCaster) staticShadowChanges.push_back(source.state.bounds);
					source.state = PrepareDraw(mesh, transform, cell);
					const bool caster = object->renderStatic && mesh->castShadows && !mesh->IsSkinned() && !mesh->vertexAnimated;
					for (std::size_t index = 0; caster && !source.state.staticCaster && index < mesh->MaterialCount(); ++index) source.state.staticCaster = !mesh->GetMaterial(index).transparent;
					if (source.state.staticCaster) staticShadowChanges.push_back(source.state.bounds);
					for (std::size_t sectionIndex = 0; sectionIndex < mesh->SectionCount(); ++sectionIndex) {
						RenderItem item{&source.state};
						SetDrawSection(item, mesh->GetSection(sectionIndex));
						source.draws.push_back(item);
					}
					source.drawReady = true;
				}
				for (const auto& item : source.draws) {
					renderItems.push_back(&item);
				}
			}
			FlushUploads();
			frustum = Culling::FromCamera(*scene.activeCamera, cameraTransform, aspectRatio);
			const Uint64 cullingStart = SDL_GetTicksNS();
			for (const auto* itemPointer : renderItems) {
				const RenderItem& item = *itemPointer;
				if (item.state->visibleGeneration != renderGeneration) {
					item.state->visibleGeneration = renderGeneration;
					item.state->visible = Culling::IsVisible(item.state->bounds, frustum);
					if (item.state->visible) {
						const Vector3 center = Scale(Add(item.state->bounds.minimum, item.state->bounds.maximum), 0.5f);
						item.state->viewDepth = Dot(Subtract(center, frustum.position), frustum.forward);
						const float nearDepth = ProjectBounds(item.state->bounds, frustum.forward).first - Dot(frustum.position, frustum.forward);
						item.state->depthBucket = std::floor(nearDepth / std::max(scene.cellSize, 1));
					}
				}
				if (!item.state->visible) continue;
				visibleItems.push_back(&item);
			}
			cullingTimeNanoseconds = SDL_GetTicksNS() - cullingStart;
			for (const auto* item : visibleItems) {
				PrepareGpuDraw(*item->state, renderGeneration);
			}
		}
		PrepareLighting(scene, frustum, scene.activeCamera ? std::max(scene.activeCamera->near, 0.01f) : 0.1f);
		FlushUploads();
		Uint32 colliderDebugVertices = 0;
		if (scene.debugMode && scene.activeCamera) {
			const auto& lines = Physics::PreparedColliderDebugLines(scene);
			PrepareColliderDebugPipeline();
			if (!lines.empty() && colliderDebugPipeline && lines.size() <= std::numeric_limits<Uint32>::max() / sizeof(Vector3)) {
				const Uint32 bytes = static_cast<Uint32>(lines.size() * sizeof(Vector3));
				if (bytes > colliderDebugCapacity) {
					ReleaseBuffer(gpuDevice, colliderDebugBuffer);
					colliderDebugBuffer = nullptr;
					colliderDebugCapacity = bytes;
				}
				colliderDebugBuffer = UploadBuffer(SDL_GPU_BUFFERUSAGE_VERTEX, lines.data(), bytes, colliderDebugBuffer, &colliderDebugTransfer);
				colliderDebugVertices = colliderDebugBuffer ? static_cast<Uint32>(lines.size()) : 0;
				FlushUploads();
			}
		}
		FrameUniforms frame{};
		frame.cameraPosition[0] = cameraTransform.position.x;
		frame.cameraPosition[1] = cameraTransform.position.y;
		frame.cameraPosition[2] = cameraTransform.position.z;
		frame.modifierTime[0] = frameTime;
		frame.fogColor[0] = scene.fogColor.x;
		frame.fogColor[1] = scene.fogColor.y;
		frame.fogColor[2] = scene.fogColor.z;
		const float farClip = scene.activeCamera ? std::max(scene.activeCamera->far, 0.01f) : 1000.0f;
		const float nearClip = scene.activeCamera ? std::min(std::max(scene.activeCamera->near, 0.01f), farClip * 0.5f) : 0.1f;
		const float fogQuality = std::isfinite(scene.fogQuality) && scene.fogQuality > 0.0f ? std::min(scene.fogQuality, 4.0f) : 1.0f;
		bool volumetricFogActive = scene.fogVolumetric && scene.activeCamera && volumetricFogSupported;
		std::array<const FogDensityInput*, maxFogDensityInputs> densityInputs{};
		std::array<const FogDensitySource*, maxFogDensityInputs> densitySources{};
		std::array<SDL_GPUTexture*, maxFogDensityInputs> densityTextures{};
		Uint32 densityInputCount = 0;
		if (volumetricFogActive) {
			for (const auto& [object, source] : scene.FogSources()) {
				const FogDensityInput& input = source->GetFogDensityInput();
				if (!ValidFogDensityInput(input)) continue;
				if (densityInputCount >= maxFogDensityInputs) {
					if (!fogDensityLimitReported) SDL_Log("Volumetric fog supports up to %u sampled density inputs", maxFogDensityInputs);
					fogDensityLimitReported = true;
					continue;
				}
				SDL_GPUTexture* densityTexture = nullptr;
				if (input.encoding == FogDensityInput::Encoding::SampledGrid) {
					densityTexture = GetFogDensityTexture(source, input);
					if (!densityTexture) continue;
				}
				else if (auto cached = fogDensityTextures.find(source); cached != fogDensityTextures.end()) {
					if (cached->second.texture) ReleaseTexture(gpuDevice, cached->second.texture);
					fogDensityTextures.erase(cached);
				}
				densitySources[densityInputCount] = source;
				densityInputs[densityInputCount] = &input;
				densityTextures[densityInputCount] = densityTexture;
				++densityInputCount;
			}
			for (auto cached = fogDensityTextures.begin(); cached != fogDensityTextures.end();) {
				if (std::find(densitySources.begin(), densitySources.begin() + densityInputCount, cached->first) != densitySources.begin() + densityInputCount) {
					++cached;
					continue;
				}
				if (cached->second.texture) ReleaseTexture(gpuDevice, cached->second.texture);
				cached = fogDensityTextures.erase(cached);
			}
		}
		else {
			for (auto& [source, cached] : fogDensityTextures) if (cached.texture) ReleaseTexture(gpuDevice, cached.texture);
			fogDensityTextures.clear();
		}
		volumetricFogActive = volumetricFogActive && (scene.fogEnabled || densityInputCount != 0);
		Uint32 frameFogWidth = 1;
		Uint32 frameFogHeight = 1;
		Uint32 frameFogSlices = fogSliceCount;
		if (volumetricFogActive) {
			const Uint32 baseWidth = std::min(fogMaxGridWidth, std::max(1u, (width + 7) / 8));
			const Uint32 baseHeight = std::min(fogMaxGridHeight, std::max(1u, (height + 7) / 8));
			frameFogWidth = std::max(1u, static_cast<Uint32>(std::ceil(baseWidth * fogQuality)));
			frameFogHeight = std::max(1u, static_cast<Uint32>(std::ceil(baseHeight * fogQuality)));
			frameFogSlices = std::max(1u, static_cast<Uint32>(std::ceil(fogSliceCount * fogQuality)));
			volumetricFogActive = EnsureFogVolumeTexture(frameFogWidth, frameFogHeight, frameFogSlices);
		}
		const float fogEndDistance = volumetricFogActive ? farClip * 0.9f : farClip;
		frame.fogParameters[1] = fogEndDistance;
		frame.fogParameters[2] = scene.fogEnabled ? 1.0f : 0.0f;
		frame.fogHeightParameters[0] = 0.35f / fogEndDistance;
		frame.fogHeightParameters[1] = std::isfinite(scene.fogFalloff) ? std::max(scene.fogFalloff, 0.0f) : 0.1f;
		frame.fogHeightParameters[2] = std::isfinite(scene.fogHeight) ? scene.fogHeight : 10.0f;
		frame.fogHeightParameters[3] = linearOutput ? 1.0f : 0.0f;
		frame.fogVolumeParameters[0] = volumetricFogActive ? 1.0f : 0.0f;
		frame.fogVolumeParameters[1] = std::isfinite(scene.fogIntensity) ? std::max(scene.fogIntensity, 0.0f) : 0.0f;
		frame.fogVolumeParameters[2] = static_cast<float>(frameFogWidth);
		frame.fogVolumeParameters[3] = static_cast<float>(frameFogHeight);
		frame.fogSliceParameters[0] = static_cast<float>(frameFogSlices);
		frame.fogScreenParameters[0] = static_cast<float>(width);
		frame.fogScreenParameters[1] = static_cast<float>(height);
		frame.fogScreenParameters[2] = static_cast<float>(frameFogWidth);
		frame.fogScreenParameters[3] = static_cast<float>(frameFogHeight);
		frame.fogViewParameters[0] = frustum.tanHalfFov;
		frame.fogViewParameters[1] = aspectRatio;
		frame.fogViewParameters[2] = nearClip;
		frame.fogViewParameters[3] = farClip;
		frame.cameraRight[0] = frustum.right.x;
		frame.cameraRight[1] = frustum.right.y;
		frame.cameraRight[2] = frustum.right.z;
		frame.cameraUp[0] = frustum.up.x;
		frame.cameraUp[1] = frustum.up.y;
		frame.cameraUp[2] = frustum.up.z;
		frame.cameraForward[0] = frustum.forward.x;
		frame.cameraForward[1] = frustum.forward.y;
		frame.cameraForward[2] = frustum.forward.z;
		frame.cameraForward[3] = scene.activeCamera ? 1.0f : 0.0f;
		frame.ambientLightDown[0] = scene.ambientLightDown.x;
		frame.ambientLightDown[1] = scene.ambientLightDown.y;
		frame.ambientLightDown[2] = scene.ambientLightDown.z;
		frame.ambientLightDown[3] = scene.ambientLight ? 1.0f : 0.0f;
		frame.ambientLightUp[0] = scene.ambientLightUp.x;
		frame.ambientLightUp[1] = scene.ambientLightUp.y;
		frame.ambientLightUp[2] = scene.ambientLightUp.z;
		frame.toneParameters[0] = std::isfinite(scene.exposure) ? std::max(scene.exposure, 0.0f) : 1.0f;
		frame.toneParameters[1] = scene.tonemapping ? 1.0f : 0.0f;
		frame.lightInfo[0] = static_cast<float>(lightRecords.size());
		PrepareLightTiles(frustum, width, height, frame);
		FlushUploads();
		const Matrix4 view = scene.activeCamera ? frustum.view : Identity();
		Matrix4 projection = scene.activeCamera ? PerspectiveFromTangent(frustum.tanHalfFov, aspectRatio, scene.activeCamera->near, scene.activeCamera->far) : Identity();
		if (scene.activeCamera) projection.values[0] = -projection.values[0];
		const Matrix4 viewProjection = Multiply(projection, view);
		if (volumetricFogActive) {
			FogComputeUniforms fogComputeUniforms{};
			fogComputeUniforms.frame = frame;
			fogComputeUniforms.densityInputCount[0] = densityInputCount;
			if (fogSliceNear != nearClip || fogSliceFar != farClip || fogSliceDistanceCount != frameFogSlices) {
				const float fogLogRange = std::log(farClip / nearClip);
				for (Uint32 slice = 0; slice < frameFogSlices; ++slice) {
					fogSliceDistances[slice] = nearClip * std::exp(fogLogRange * (static_cast<float>(slice) + 0.5f) / frameFogSlices);
				}
				fogSliceNear = nearClip;
				fogSliceFar = farClip;
				fogSliceDistanceCount = frameFogSlices;
			}
			for (Uint32 slice = 0; slice < frameFogSlices; ++slice) fogComputeUniforms.sliceDistances[slice / 4][slice % 4] = fogSliceDistances[slice];

			auto setExponentialInput = [](FogDensityInputUniforms& target, float density, float height, float falloff, float endDistance) {
				target.parameters[0] = static_cast<float>(FogDensityInput::Encoding::ExponentialHeight);
				target.parameters[1] = density;
				target.parameters[2] = falloff;
				target.parameters[3] = height;
				target.grid[3] = endDistance;
			};
			setExponentialInput(fogComputeUniforms.densityInputs[0], frame.fogHeightParameters[0], frame.fogHeightParameters[2], frame.fogHeightParameters[1], frame.fogParameters[1]);
			for (Uint32 index = 0; index < densityInputCount; ++index) {
				const FogDensityInput& input = *densityInputs[index];
				FogDensityInputUniforms& target = fogComputeUniforms.densityInputs[index + 1];
				if (input.encoding == FogDensityInput::Encoding::ExponentialHeight) {
					setExponentialInput(target, input.density, input.height, input.falloff, input.endDistance);
					continue;
				}
				target.parameters[0] = static_cast<float>(FogDensityInput::Encoding::SampledGrid);
				target.boundsMinimum[0] = input.bounds.minimum.x;
				target.boundsMinimum[1] = input.bounds.minimum.y;
				target.boundsMinimum[2] = input.bounds.minimum.z;
				target.boundsMaximum[0] = input.bounds.maximum.x;
				target.boundsMaximum[1] = input.bounds.maximum.y;
				target.boundsMaximum[2] = input.bounds.maximum.z;
				target.grid[0] = static_cast<float>(input.width);
				target.grid[1] = static_cast<float>(input.heightSamples);
				target.grid[2] = static_cast<float>(input.depth);
			}
			FlushUploads();
			SDL_GPUStorageTextureReadWriteBinding fogWrite{};
			fogWrite.texture = fogVolumeTexture;
			fogWrite.mip_level = 0;
			fogWrite.layer = 0;
			SDL_PushGPUComputeUniformData(commandBuffer, 0, &fogComputeUniforms, sizeof(fogComputeUniforms));
			SDL_GPUComputePass* fogPass = SDL_BeginGPUComputePass(commandBuffer, &fogWrite, 1, nullptr, 0);
			if (fogPass) {
				ComputePassOwner fogOwner{fogPass};
				SDL_BindGPUComputePipeline(fogPass, fogComputePipeline);
				SDL_GPUTextureSamplerBinding densityBindings[maxFogDensityInputs]{};
				for (Uint32 index = 0; index < maxFogDensityInputs; ++index) densityBindings[index] = {densityTextures[index] ? densityTextures[index] : emptyFogVolumeTexture, fogSampler};
				SDL_BindGPUComputeSamplers(fogPass, 0, densityBindings, maxFogDensityInputs);
				SDL_DispatchGPUCompute(fogPass, (frameFogWidth + 7) / 8, (frameFogHeight + 7) / 8, 1);
			}
			else {
				SDL_Log("Volumetric fog compute pass unavailable: %s", SDL_GetError());
				volumetricFogActive = false;
				frame.fogVolumeParameters[0] = 0.0f;
				frame.fogParameters[1] = farClip;
				frame.fogHeightParameters[0] = 0.35f / farClip;
				volumetricFogSupported = false;
			}
		}
		if (!volumetricFogActive) for (int channel = 0; channel < 3; ++channel) frame.fogColor[channel] *= (frame.ambientLightDown[channel] + frame.ambientLightUp[channel]) * 0.5f * frame.ambientLightDown[3] * frame.fogVolumeParameters[1];
		bool needsSceneDepth = false;
		for (const auto* item : visibleItems) {
			auto& prepared = item->state->gpu->materials.at(item->materialIndex);
			ResolvePipeline(prepared, prepared.preparedTransparent ? MeshPass::Transparent : MeshPass::Opaque, item->state->mesh->cullBackfaces);
			needsSceneDepth = needsSceneDepth || !prepared.cachedMaterial->depthSurfaceSource.empty();
		}
		if (depthWidth != width || depthHeight != height) {
			for (auto* texture : {depthTexture, sceneColorTexture, sceneDepthTexture, sceneColorCopy}) ReleaseTexture(gpuDevice, texture);
			depthTexture = CreateDepthTexture(width, height);
			sceneColorTexture = CreateColorTexture(width, height, true);
			sceneDepthTexture = sceneColorCopy = nullptr;
			depthWidth = width; depthHeight = height;
		}
		const auto transparent = SortDraws();
		auto makeObjectUniforms = [&](const RenderItem& item, const GpuMeshMaterial& material) {
			if (item.state->mvpGeneration != renderGeneration) {
				item.state->mvp = Multiply(viewProjection, item.state->model);
				item.state->mvpGeneration = renderGeneration;
			}
			return PrepareObjectUniforms(item, material, item.state->mvp, frameTime);
		};
		RenderShadows(commandBuffer, frameTime);
		SDL_PushGPUFragmentUniformData(commandBuffer, 1, &frame, sizeof(frame));
		auto depthBoundary = visibleItems.end();
		if (needsSceneDepth) {
			depthBoundary = std::stable_partition(visibleItems.begin(), transparent, [](const RenderItem* item) {
				const auto& material = item->state->mesh->GetMaterial(item->materialIndex);
				return !material.excludeFromSceneDepth && material.depthSurfaceSource.empty();
			});
			if (!sceneDepthTexture) sceneDepthTexture = CreateDepthTexture(width, height, true);
			if (!sceneColorCopy) sceneColorCopy = CreateColorTexture(width, height, false);
		}
		SDL_GPUColorTargetInfo colorInfo{};
		colorInfo.texture = sceneColorTexture;
		auto encode = [&](float value) {
			value = std::max(value, 0.0f) * frame.toneParameters[0];
			if (scene.tonemapping) value = std::clamp(value * (2.51f * value + 0.03f) / (value * (2.43f * value + 0.59f) + 0.14f), 0.0f, 1.0f);
			return linearOutput ? value : value <= 0.0031308f ? value * 12.92f : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
		};
		const Vector3 background{encode(scene.backgroundColor.x), encode(scene.backgroundColor.y), encode(scene.backgroundColor.z)};
		colorInfo.clear_color = {background.x, background.y, background.z, 1.0f};
		colorInfo.load_op = SDL_GPU_LOADOP_CLEAR;
		colorInfo.store_op = SDL_GPU_STOREOP_STORE;
		SDL_GPUDepthStencilTargetInfo depthInfo{};
		depthInfo.texture = depthTexture;
		depthInfo.clear_depth = 1.0f;
		depthInfo.load_op = SDL_GPU_LOADOP_CLEAR;
		depthInfo.store_op = needsSceneDepth ? SDL_GPU_STOREOP_STORE : SDL_GPU_STOREOP_DONT_CARE;
		depthInfo.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
		depthInfo.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
		SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(commandBuffer, &colorInfo, 1, &depthInfo);
		if (!pass) {
			SDL_Log("Begin main render pass: %s", SDL_GetError());
			return;
		}
		std::optional<RenderPassOwner> passOwner;
		passOwner.emplace(pass);
		if (volumetricFogActive) {
			struct BackgroundUniforms { float color[4]; } backgroundUniforms{{scene.backgroundColor.x, scene.backgroundColor.y, scene.backgroundColor.z, 1.0f}};
			SDL_PushGPUFragmentUniformData(commandBuffer, 0, &backgroundUniforms, sizeof(backgroundUniforms));
			SDL_BindGPUGraphicsPipeline(pass, fogBackgroundPipeline);
			SDL_GPUTextureSamplerBinding fogBinding{fogVolumeTexture, fogSampler};
			SDL_BindGPUFragmentSamplers(pass, 0, &fogBinding, 1);
			SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
			++drawCallCount;
		}
		SDL_GPUGraphicsPipeline* activePipeline = nullptr;
		std::array<SDL_GPUTexture*, 9> activeTextures{};
		GpuMaterial* activeMaterial = nullptr;
		BufferBindings buffers;
		SDL_GPUBuffer* lightingBuffers[] = {lightStorage.buffer, tileStorage.buffer, shadowViewStorage.buffer};
		SDL_GPUTexture* cascadeShadowTexture = shadowPools[0].texture ? shadowPools[0].texture : emptyShadowTexture;
		SDL_GPUTexture* localShadowTexture = shadowPools[1].texture ? shadowPools[1].texture : emptyShadowTexture;
		for (auto draw = visibleItems.begin(); draw != visibleItems.end(); ++draw) {
			if (draw == depthBoundary) {
				passOwner.reset();
				if (SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(commandBuffer)) {
					SDL_GPUTextureLocation source{}, destination{};
					source.texture = depthTexture;
					destination.texture = sceneDepthTexture;
					SDL_CopyGPUTextureToTexture(copy, &source, &destination, width, height, 1, false);
					source.texture = sceneColorTexture;
					destination.texture = sceneColorCopy;
					SDL_CopyGPUTextureToTexture(copy, &source, &destination, width, height, 1, false);
					SDL_EndGPUCopyPass(copy);
				}
				colorInfo.load_op = SDL_GPU_LOADOP_LOAD;
				depthInfo.load_op = SDL_GPU_LOADOP_LOAD;
				depthInfo.store_op = SDL_GPU_STOREOP_DONT_CARE;
				pass = SDL_BeginGPURenderPass(commandBuffer, &colorInfo, 1, &depthInfo);
				if (!pass) {
					SDL_Log("Resume main render pass: %s", SDL_GetError());
					return;
				}
				passOwner.emplace(pass);
				SDL_PushGPUFragmentUniformData(commandBuffer, 1, &frame, sizeof(frame));
				activePipeline = nullptr;
				activeTextures = {};
				activeMaterial = nullptr;
				buffers = {};
			}
			const RenderItem& item = **draw;
			Mesh* mesh = item.state->mesh;
			GpuMesh& gpuMesh = *item.state->gpu;
			const Material& material = mesh->GetMaterial(item.materialIndex);
			GpuMeshMaterial& gpuMeshMaterial = gpuMesh.materials.at(item.materialIndex);
			GpuMaterial* activeGpuMaterial = gpuMeshMaterial.material;
			SDL_GPUGraphicsPipeline* meshPipeline = gpuMeshMaterial.mainPipelines[mesh->cullBackfaces ? 1 : 0];
			if (!meshPipeline || !lightStorage.buffer || !tileStorage.buffer || !shadowViewStorage.buffer) continue;
			if (meshPipeline != activePipeline) {
				SDL_BindGPUGraphicsPipeline(pass, meshPipeline);
				SDL_BindGPUFragmentStorageBuffers(pass, 0, lightingBuffers, 3);
				activePipeline = meshPipeline;
			}
			visibleTriangles += item.indexCount / 3 * (mesh->instanced ? mesh->instances.size() : 1);
			ObjectUniforms vertex = makeObjectUniforms(item, gpuMeshMaterial);
			const Uint32 instanceCount = mesh->instanced ? gpuMesh.uploadedInstanceCount : 1;
			FragmentUniforms fragment = gpuMeshMaterial.fragment;
			if (gpuMesh.lightingTexture) fragment.lightingParameters[0] = static_cast<float>(static_cast<Uint32>(fragment.lightingParameters[0]) | 128u);
			if (!mesh->cullBackfaces) fragment.lightingParameters[0] = static_cast<float>(static_cast<Uint32>(fragment.lightingParameters[0]) | 32u);
			int probe = item.state->probe == -2 ? FindCapture(Scale(Add(item.state->bounds.minimum, item.state->bounds.maximum), 0.5f)) : item.state->probe;
			if (!reflectionTexture || probe >= static_cast<int>(reflectionCaptures.size())) probe = -1;
			if (probe >= 0) {
				const auto& capture = *reflectionCaptures[probe];
				fragment.probePosition[0] = capture.center.x; fragment.probePosition[1] = capture.center.y; fragment.probePosition[2] = capture.center.z; fragment.probePosition[3] = static_cast<float>(probe);
				fragment.probeExtent[0] = capture.extent.x; fragment.probeExtent[1] = capture.extent.y; fragment.probeExtent[2] = capture.extent.z; fragment.probeExtent[3] = static_cast<float>(capture.levels - 1);
				fragment.probeParameters[0] = capture.brightness;
				for (int term = 0; term < 4; ++term) for (int channel = 0; channel < 3; ++channel) fragment.probeIrradiance[term][channel] = capture.irradiance[term * 3 + channel];
			}
			else fragment.probePosition[3] = -1.0f;
			SDL_PushGPUVertexUniformData(commandBuffer, 0, &vertex, sizeof(vertex));
			SDL_PushGPUFragmentUniformData(commandBuffer, 0, &fragment, sizeof(fragment));
			buffers.Bind(pass, *item.state);
			SDL_GPUTextureSamplerBinding bindings[9]{};
			bindings[0] = {activeGpuMaterial->textures[0], sampler};
			bindings[1] = {activeGpuMaterial->textures[1], sampler};
			bindings[2] = {activeGpuMaterial->textures[2], sampler};
			bindings[3] = {volumetricFogActive ? fogVolumeTexture : emptyFogVolumeTexture, fogSampler ? fogSampler : sampler};
			bindings[4] = {gpuMesh.lightingTexture ? gpuMesh.lightingTexture : whiteTexture, lightmapSampler};
			bindings[5] = {gpuMesh.shadowMaskTexture ? gpuMesh.shadowMaskTexture : whiteTexture, lightmapSampler};
			bindings[6] = {cascadeShadowTexture, shadowSampler};
			bindings[7] = {localShadowTexture, shadowSampler};
			bindings[8] = {reflectionTexture ? reflectionTexture : emptyReflectionTexture, reflectionSampler};
			bool texturesChanged = false;
			for (std::size_t index = 0; index < activeTextures.size(); ++index) {
				texturesChanged = texturesChanged || activeTextures[index] != bindings[index].texture;
				activeTextures[index] = bindings[index].texture;
			}
			if (texturesChanged) SDL_BindGPUFragmentSamplers(pass, 0, bindings, 9);
			if (!material.depthSurfaceSource.empty()) {
				const SDL_GPUTextureSamplerBinding sceneBindings[] = {{sceneDepthTexture, lightmapSampler}, {sceneColorCopy, lightmapSampler}};
				SDL_BindGPUFragmentSamplers(pass, 9, sceneBindings, 2);
			}
			SDL_GPUTextureSamplerBinding vertexBindings[2] = {{activeGpuMaterial->textures[3], sampler}, {activeGpuMaterial->textures[4], sampler}};
			if (activeMaterial != activeGpuMaterial) SDL_BindGPUVertexSamplers(pass, 0, vertexBindings, 2);
			activeMaterial = activeGpuMaterial;
			SDL_DrawGPUIndexedPrimitives(pass, item.indexCount, instanceCount, item.firstIndex, 0, 0);
			++drawCallCount;
		}
		if (colliderDebugVertices) {
			SDL_BindGPUGraphicsPipeline(pass, colliderDebugPipeline);
			SDL_GPUBufferBinding binding{colliderDebugBuffer, 0};
			SDL_BindGPUVertexBuffers(pass, 0, &binding, 1);
			SDL_PushGPUVertexUniformData(commandBuffer, 0, viewProjection.values, sizeof(viewProjection.values));
			SDL_DrawGPUPrimitives(pass, colliderDebugVertices, 1, 0, 0);
			++drawCallCount;
		}
		passOwner.reset();
		SDL_GPUBlitInfo blit{};
		blit.source = {sceneColorTexture, 0, 0, 0, 0, width, height};
		blit.destination = {colorTarget, 0, 0, 0, 0, width, height};
		blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
		blit.filter = SDL_GPU_FILTER_NEAREST;
		SDL_BlitGPUTexture(commandBuffer, &blit);
		triangleCountString = std::to_string(visibleTriangles) + "/" + std::to_string(sceneTriangleCount);
		renderTimeNanoseconds = SDL_GetTicksNS() - renderStart;
	}

	std::string FPS() { return fpsString; }
	std::string FrameTime() { return Milliseconds(Time::deltaTime * 1000.0); }
	std::string CullingTime() { return Milliseconds(cullingTimeNanoseconds / 1000000.0); }
	std::string RenderCpuTime() { return Milliseconds(renderTimeNanoseconds / 1000000.0); }
	std::string SubmitCpuTime() { return Milliseconds(submitTimeNanoseconds / 1000000.0); }
	std::string GPUCompletionTime() { return hasGpuCompletionLatency ? Milliseconds(gpuCompletionLatencyNanoseconds / 1000000.0) : "pending"; }
	std::string DrawCalls() { return std::to_string(drawCallCount); }
	std::string TriangleCount() { return triangleCountString; }
	std::string UploadBytes() { return std::to_string(frameUploadedBytes); }
	std::string PeakUploadBytes() { return std::to_string(peakUploadBytes); }
	std::string TextureBytes() { return std::to_string(textureBytes); }
	std::string BufferBytes() { return std::to_string(bufferBytes); }
	std::string PeakResourceBytes() { return std::to_string(peakResourceBytes); }
	std::string BatchRebuilds() { return std::to_string(meshRebuildCount); }
	std::string MedianFrameTime() { return Milliseconds(medianFrameTime); }
	std::string SlowFrameTime() { return Milliseconds(slowFrameTime); }

	void Submit(SDL_GPUCommandBuffer* commandBuffer) {
		FlushUploads();
		frameUploadedBytes = uploadedBytes - previousUploadedBytes;
		previousUploadedBytes = uploadedBytes;
		UpdateGpuCompletionLatency();
		const Uint64 submitStart = SDL_GetTicksNS();
		SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(commandBuffer);
		const Uint64 submittedAt = SDL_GetTicksNS();
		submitTimeNanoseconds = submittedAt - submitStart;
		if (fence) pendingGpuSubmissions.push_back({fence, submittedAt});
		else SDL_Log("Submit frame command buffer: %s", SDL_GetError());
	}

	void Shutdown() {
		ReleaseStorage(lightStorage);
		ReleaseStorage(tileStorage);
		ReleaseStorage(shadowViewStorage);
		ClearShadowCaches();
		for (auto& pool : shadowPools) {
			if (pool.texture) ReleaseTexture(gpuDevice, pool.texture);
			pool = {};
		}
		if (emptyShadowTexture) ReleaseTexture(gpuDevice, emptyShadowTexture);
		emptyShadowTexture = nullptr;
		if (shadowSampler) SDL_ReleaseGPUSampler(gpuDevice, shadowSampler);
		shadowSampler = nullptr;
		if (lightmapSampler) SDL_ReleaseGPUSampler(gpuDevice, lightmapSampler);
		lightmapSampler = nullptr;
		if (reflectionSampler) SDL_ReleaseGPUSampler(gpuDevice, reflectionSampler);
		reflectionSampler = nullptr;
		if (reflectionTexture) ReleaseTexture(gpuDevice, reflectionTexture);
		if (emptyReflectionTexture) ReleaseTexture(gpuDevice, emptyReflectionTexture);
		reflectionTexture = nullptr;
		emptyReflectionTexture = nullptr;
		reflectionCaptures.clear();
		lightRecords.clear();
		shadowViews.clear();
		tileData.clear();
		if (fogComputePipeline) SDL_ReleaseGPUComputePipeline(gpuDevice, fogComputePipeline);
		fogComputePipeline = nullptr;
		if (fogBackgroundPipeline) SDL_ReleaseGPUGraphicsPipeline(gpuDevice, fogBackgroundPipeline);
		fogBackgroundPipeline = nullptr;
		if (fogSampler) SDL_ReleaseGPUSampler(gpuDevice, fogSampler);
		fogSampler = nullptr;
		if (fogVolumeTexture) ReleaseTexture(gpuDevice, fogVolumeTexture);
		if (emptyFogVolumeTexture) ReleaseTexture(gpuDevice, emptyFogVolumeTexture);
		for (auto& entry : fogDensityTextures) if (entry.second.texture) ReleaseTexture(gpuDevice, entry.second.texture);
		fogDensityTextures.clear();
		fogVolumeTexture = nullptr;
		emptyFogVolumeTexture = nullptr;
		fogGridWidth = 0;
		fogGridHeight = 0;
		fogGridSlices = 0;
		fogDensityGridSupported = false;
		fogDensityLimitReported = false;
		fogDensityFormatReported = false;
		volumetricFogSupported = false;
		if (colliderDebugPipeline) SDL_ReleaseGPUGraphicsPipeline(gpuDevice, colliderDebugPipeline);
		colliderDebugPipeline = nullptr;
		ReleaseBuffer(gpuDevice, colliderDebugBuffer);
		colliderDebugBuffer = nullptr;
		colliderDebugCapacity = 0;
		if (colliderDebugTransfer.buffer) ReleaseTransferBuffer(gpuDevice, colliderDebugTransfer.buffer);
		colliderDebugTransfer = {};
		if (uploadCommandBuffer) {
			if (uploadPass) SDL_EndGPUCopyPass(uploadPass);
			SDL_CancelGPUCommandBuffer(uploadCommandBuffer);
			ReleaseUploadTransfers();
			uploadCommandBuffer = nullptr;
			uploadPass = nullptr;
		}
		for (auto& [key, pipeline] : pipelineCache) SDL_ReleaseGPUGraphicsPipeline(gpuDevice, pipeline);
		pipelineCache.clear();
		for (auto& [key, shader] : stageCache) SDL_ReleaseGPUShader(gpuDevice, shader);
		stageCache.clear();
		for (const auto& submission : pendingGpuSubmissions) SDL_ReleaseGPUFence(gpuDevice, submission.fence);
		pendingGpuSubmissions.clear();
		ReleaseSceneResources();
		while (!textures.empty()) {
			auto& entry = textures.begin()->second;
			auto* texture = entry.texture;
			entry.references = 1;
			ReleaseTexture(gpuDevice, texture);
		}
		if (whiteTexture) ReleaseTexture(gpuDevice, whiteTexture);
		if (sampler) SDL_ReleaseGPUSampler(gpuDevice, sampler);
		if (depthTexture) ReleaseTexture(gpuDevice, depthTexture);
		if (sceneDepthTexture) ReleaseTexture(gpuDevice, sceneDepthTexture);
		if (sceneColorTexture) ReleaseTexture(gpuDevice, sceneColorTexture);
		if (sceneColorCopy) ReleaseTexture(gpuDevice, sceneColorCopy);
		depthTexture = nullptr;
		sceneDepthTexture = nullptr;
		sceneColorTexture = nullptr;
		sceneColorCopy = nullptr;
		batchCellSize = -1;
		depthWidth = 0;
		depthHeight = 0;
		fpsElapsed = 0.0f;
		fpsFrames = 0;
		hasGpuCompletionLatency = false;
		meshRebuildCount = 0;
		uploadedBytes = 0;
		previousUploadedBytes = 0;
		frameUploadedBytes = 0;
		peakUploadBytes = 0;
		allocations.clear();
		textureBytes = 0;
		bufferBytes = 0;
		peakResourceBytes = 0;
		frameSampleCount = 0;
		frameSampleIndex = 0;
		medianFrameTime = 0.0f;
		slowFrameTime = 0.0f;
		whiteTexture = nullptr;
		sampler = nullptr;
		samplerAnisotropy = 0;
		gpuDevice = nullptr;
	}
}


namespace Sapphire::Detail {
	struct LightingHasher {
		std::uint64_t state = 1469598103934665603ull;
		void Bytes(const void* data, std::size_t size) {
			const auto* bytes = static_cast<const std::uint8_t*>(data);
			for (std::size_t index = 0; index < size; ++index) state = (state ^ bytes[index]) * 1099511628211ull;
		}
		template <typename T> void Value(const T& value) { Bytes(&value, sizeof(value)); }
		void Text(const std::string& value) { Value(value.size()); Bytes(value.data(), value.size()); }
		void Vector(const Vector3& value) { Value(value.x); Value(value.y); Value(value.z); }
	};

	const MeshData& BakeSource(const Object& object, const Mesh& mesh) {
		return object.bakedLighting && mesh.revision == object.bakedLighting->attachedRevision ? object.bakedLighting->sourceData : mesh.data;
	}

	void CollectStaticLights(const std::vector<std::unique_ptr<Object>>& objects, std::vector<Object*>& owners, std::vector<Graphics::RayTracing::TraceLight>& lights) {
		for (const auto& object : objects) {
			if (object->deleteRequested) continue;
			const auto* light = object->GetComponent<Light>();
			Graphics::RayTracing::TraceLight record{};
			if (!light || !light->renderStatic || !Graphics::PrepareTraceLight(*object, *light, record)) continue;
			owners.push_back(object.get());
			lights.push_back(record);
		}
		const auto channels = Graphics::AssignShadowChannels(lights);
		for (std::size_t index = 0; index < lights.size(); ++index) lights[index].flags[2] = channels[index] >= 0 ? static_cast<std::uint32_t>(channels[index]) : 0xFFFFFFFFu;
	}

	std::uint64_t LightingFingerprint(Scene& scene) {
		LightingHasher hash;
		hash.Value(std::uint32_t{9});
		hash.Value(scene.mapResolution);
		hash.Value(scene.mapDensity);
		hash.Value(scene.reflectionResolution);
		const auto& objects = scene.Objects();
		for (std::size_t index = 0; index < objects.size(); ++index) {
			const auto& object = objects[index];
			if (object->deleteRequested) continue;
			const auto* light = object->GetComponent<Light>();
			if (light && (!light->renderStatic || !light->enabled)) light = nullptr;
			const auto* mesh = object->GetComponent<Mesh>();
			const auto* probe = object->GetComponent<ReflectionProbe>();
			if (!mesh && !light && !probe) continue;
			hash.Value(index);
			hash.Vector(object->transform.position);
			hash.Vector(object->transform.rotation);
			hash.Vector(TransformAccess::Scale(object->transform));
			if (light) std::apply([&](const auto&... values) { (hash.Value(values), ...); }, light->LightingKey());
			if (probe) hash.Vector(probe->size);
			if (!mesh) continue;
			const auto& data = BakeSource(*object, *mesh);
			hash.Value(object->renderStatic);
			hash.Value(object->mapResolution);
			hash.Value(mesh->cullBackfaces);
			hash.Value(mesh->instanced);
			hash.Value(mesh->vertexAnimated);
			hash.Value(data.vertices.size());
			for (const auto& vertex : data.vertices) {
				hash.Vector(vertex.position);
				hash.Vector(vertex.normal);
			}
			hash.Value(data.indices.size());
			hash.Bytes(data.indices.data(), data.indices.size() * sizeof(std::uint32_t));
			hash.Value(data.skinWeights.size());
			hash.Value(mesh->instances.size());
			for (const auto& instance : mesh->instances) {
				hash.Vector(instance.position);
				hash.Vector(instance.rotation);
				hash.Vector(instance.scale);
			}
			for (std::size_t section = 0; section < mesh->SectionCount(); ++section) {
				const auto value = mesh->GetSection(section);
				hash.Value(value.firstIndex);
				hash.Value(value.indexCount);
				hash.Value(value.materialIndex);
			}
			for (std::size_t material = 0; material < mesh->MaterialCount(); ++material) {
				const auto& value = mesh->GetMaterial(material);
				hash.Vector(value.baseColor);
				hash.Vector(value.emissive);
				hash.Value(value.roughness);
				hash.Value(value.metallic);
				hash.Value(value.unlit);
				hash.Value(value.transparent);
				hash.Value(value.HasShaderModifiers());
				hash.Text(value.baseTexturePath);
			}
		}
		return hash.state;
	}

	bool SaveLighting(const std::filesystem::path& path, std::uint64_t fingerprint, const std::vector<std::shared_ptr<LightingPage>>& pages, const std::vector<std::pair<std::uint32_t, std::shared_ptr<BakedLighting>>>& receivers, const std::vector<std::shared_ptr<const ReflectionCapture>>& captures) {
		try {
			std::error_code directoryError;
			std::filesystem::create_directories(path.parent_path(), directoryError);
			std::filesystem::path pending = path;
			pending += ".pending";
			{
				std::ofstream file(pending, std::ios::binary | std::ios::trunc);
				if (!file) return false;
				auto write = [&](const void* data, std::size_t size) { file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size)); };
				const std::uint32_t pageCount = static_cast<std::uint32_t>(pages.size());
				write("SBL7", 4);
				write(&fingerprint, sizeof(fingerprint));
				write(&pageCount, sizeof(pageCount));
				for (const auto& page : pages) {
					const std::uint32_t resolution = static_cast<std::uint32_t>(page->resolution);
					write(&resolution, sizeof(resolution));
					write(page->irradiance.data(), page->irradiance.size() * sizeof(std::uint32_t));
					write(page->shadowMask.data(), page->shadowMask.size() * sizeof(std::uint32_t));
				}
				const std::uint32_t count = static_cast<std::uint32_t>(receivers.size());
				write(&count, sizeof(count));
				for (const auto& [index, bake] : receivers) {
					std::uint32_t pageIndex = 0;
					for (std::size_t page = 0; page < pages.size(); ++page) if (pages[page] == bake->page) pageIndex = static_cast<std::uint32_t>(page);
					const std::uint64_t uvCount = bake->triangleUVs.size();
					write(&index, sizeof(index));
					write(&pageIndex, sizeof(pageIndex));
					write(&uvCount, sizeof(uvCount));
					write(bake->triangleUVs.data(), uvCount * sizeof(std::array<float, 2>));
				}
				const std::uint32_t captureCount = static_cast<std::uint32_t>(captures.size());
				write(&captureCount, sizeof(captureCount));
				for (const auto& capture : captures) {
					const float bounds[7] = {capture->center.x, capture->center.y, capture->center.z, capture->extent.x, capture->extent.y, capture->extent.z, capture->brightness};
					const std::uint32_t size[2] = {static_cast<std::uint32_t>(capture->resolution), static_cast<std::uint32_t>(capture->levels)};
					write(bounds, sizeof(bounds));
					write(capture->irradiance.data(), capture->irradiance.size() * sizeof(float));
					write(size, sizeof(size));
					write(capture->texels.data(), capture->texels.size() * sizeof(std::uint32_t));
				}
				if (!file) return false;
			}
			std::error_code error;
			std::filesystem::rename(pending, path, error);
			if (error) {
				std::filesystem::remove(path, error);
				std::filesystem::rename(pending, path, error);
			}
			if (error) std::filesystem::remove(pending, error);
			return !error;
		}
		catch (...) { return false; }
	}

	std::uint32_t PackUnsignedFloat(float value, int mantissaBits) {
		if (!(value > 0.0f)) return 0;
		if (!std::isfinite(value)) value = 65000.0f;
		std::uint32_t bits = 0;
		std::memcpy(&bits, &value, sizeof(bits));
		const int exponent = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
		const std::uint32_t mantissa = bits & 0x7FFFFFu;
		if (exponent >= 31) return (30u << mantissaBits) | ((1u << mantissaBits) - 1u);
		if (exponent <= 0) {
			const int shift = 1 - exponent + (23 - mantissaBits);
			return shift > 24 ? 0u : (mantissa | 0x800000u) >> shift;
		}
		return (static_cast<std::uint32_t>(exponent) << mantissaBits) | (mantissa >> (23 - mantissaBits));
	}

	std::uint32_t PackRadiance(const std::array<float, 3>& color) {
		return PackUnsignedFloat(color[0], 6) | (PackUnsignedFloat(color[1], 6) << 11) | (PackUnsignedFloat(color[2], 5) << 22);
	}

	int CaptureLevels(int resolution) {
		int levels = 1;
		while ((resolution >> levels) >= 4) ++levels;
		return levels;
	}

	std::size_t CaptureTexels(int resolution, int levels) {
		std::size_t texels = 0;
		for (int level = 0; level < levels; ++level) texels += static_cast<std::size_t>(6) * (resolution >> level) * (resolution >> level);
		return texels;
	}

	Vector3 CubeDirection(int face, float u, float v) {
		switch (face) {
		case 0: return Math::Normalize({1.0f, -v, -u});
		case 1: return Math::Normalize({-1.0f, -v, u});
		case 2: return Math::Normalize({u, 1.0f, v});
		case 3: return Math::Normalize({u, -1.0f, -v});
		case 4: return Math::Normalize({u, -v, 1.0f});
		default: return Math::Normalize({-u, -v, -1.0f});
		}
	}

	void CubeCoordinates(const Vector3& direction, int& face, float& u, float& v) {
		const float x = std::abs(direction.x), y = std::abs(direction.y), z = std::abs(direction.z);
		if (x >= y && x >= z) {
			face = direction.x > 0.0f ? 0 : 1;
			u = (direction.x > 0.0f ? -direction.z : direction.z) / x;
			v = -direction.y / x;
		}
		else if (y >= z) {
			face = direction.y > 0.0f ? 2 : 3;
			u = direction.x / y;
			v = (direction.y > 0.0f ? direction.z : -direction.z) / y;
		}
		else {
			face = direction.z > 0.0f ? 4 : 5;
			u = (direction.z > 0.0f ? direction.x : -direction.x) / z;
			v = -direction.y / z;
		}
	}

	std::vector<std::uint32_t> PrefilterCapture(const std::vector<std::array<float, 3>>& radiance, int resolution, int levels) {
		std::vector<std::vector<std::array<float, 3>>> mips(static_cast<std::size_t>(levels));
		mips[0] = radiance;
		for (int level = 1; level < levels; ++level) {
			const int size = resolution >> level, previous = resolution >> (level - 1);
			mips[level].resize(static_cast<std::size_t>(6) * size * size);
			for (int face = 0; face < 6; ++face) for (int y = 0; y < size; ++y) for (int x = 0; x < size; ++x) {
				std::array<float, 3> sum{};
				for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
					const auto& texel = mips[level - 1][(static_cast<std::size_t>(face) * previous + y * 2 + dy) * previous + x * 2 + dx];
					for (int channel = 0; channel < 3; ++channel) sum[channel] += texel[channel] * 0.25f;
				}
				mips[level][(static_cast<std::size_t>(face) * size + y) * size + x] = sum;
			}
		}
		auto sampleLevel = [&](int level, const Vector3& direction) {
			const int size = resolution >> level;
			int face = 0;
			float u = 0.0f, v = 0.0f;
			CubeCoordinates(direction, face, u, v);
			const float sx = std::clamp((u + 1.0f) * 0.5f * size - 0.5f, 0.0f, static_cast<float>(size - 1));
			const float sy = std::clamp((v + 1.0f) * 0.5f * size - 0.5f, 0.0f, static_cast<float>(size - 1));
			const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
			const int x1 = std::min(x0 + 1, size - 1), y1 = std::min(y0 + 1, size - 1);
			const float fx = sx - x0, fy = sy - y0;
			const auto* base = mips[level].data() + static_cast<std::size_t>(face) * size * size;
			std::array<float, 3> color{};
			for (int channel = 0; channel < 3; ++channel) {
				const float top = base[y0 * size + x0][channel] * (1.0f - fx) + base[y0 * size + x1][channel] * fx;
				const float bottom = base[y1 * size + x0][channel] * (1.0f - fx) + base[y1 * size + x1][channel] * fx;
				color[channel] = top * (1.0f - fy) + bottom * fy;
			}
			return color;
		};
		constexpr int sampleCount = 128;
		constexpr float pi = 3.14159265358979323846f;
		const float texelAngle = 4.0f * pi / (6.0f * resolution * resolution);
		std::vector<std::uint32_t> packed;
		packed.reserve(CaptureTexels(resolution, levels));
		for (int level = 0; level < levels; ++level) {
			const int size = resolution >> level;
			const float roughness = levels > 1 ? static_cast<float>(level) / (levels - 1) : 0.0f;
			const float alpha = std::max(roughness * roughness, 0.0001f);
			const float alpha2 = alpha * alpha;
			for (int face = 0; face < 6; ++face) for (int y = 0; y < size; ++y) for (int x = 0; x < size; ++x) {
				if (level == 0) {
					packed.push_back(PackRadiance(mips[0][(static_cast<std::size_t>(face) * size + y) * size + x]));
					continue;
				}
				const Vector3 normal = CubeDirection(face, (x + 0.5f) / size * 2.0f - 1.0f, (y + 0.5f) / size * 2.0f - 1.0f);
				const Vector3 tangent = Math::Normalize(Math::Cross(std::abs(normal.z) < 0.999f ? Vector3{0.0f, 0.0f, 1.0f} : Vector3{1.0f, 0.0f, 0.0f}, normal));
				const Vector3 bitangent = Math::Cross(normal, tangent);
				std::array<float, 3> color{};
				float weight = 0.0f;
				for (int sample = 0; sample < sampleCount; ++sample) {
					std::uint32_t bits = static_cast<std::uint32_t>(sample);
					bits = (bits << 16u) | (bits >> 16u);
					bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
					bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
					bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
					bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
					const float phi = 2.0f * pi * (sample + 0.5f) / sampleCount;
					const float random = bits * (1.0f / 4294967296.0f);
					const float cosine = std::sqrt((1.0f - random) / (1.0f + (alpha2 - 1.0f) * random));
					const float sine = std::sqrt(std::max(1.0f - cosine * cosine, 0.0f));
					const Vector3 half = Math::Add(Math::Add(Math::Scale(tangent, sine * std::cos(phi)), Math::Scale(bitangent, sine * std::sin(phi))), Math::Scale(normal, cosine));
					const Vector3 light = Math::Subtract(Math::Scale(half, 2.0f * cosine), normal);
					const float lightCosine = Math::Dot(normal, light);
					if (lightCosine <= 0.0f) continue;
					const float denominator = cosine * cosine * (alpha2 - 1.0f) + 1.0f;
					const float density = alpha2 / (pi * denominator * denominator) * 0.25f;
					const float lod = std::clamp(0.5f * std::log2(1.0f / (sampleCount * std::max(density, 1e-6f)) / texelAngle) + 1.0f, 0.0f, static_cast<float>(levels - 1));
					const int lower = static_cast<int>(lod), upper = std::min(lower + 1, levels - 1);
					const float blend = lod - lower;
					const auto first = sampleLevel(lower, light), second = sampleLevel(upper, light);
					for (int channel = 0; channel < 3; ++channel) color[channel] += (first[channel] * (1.0f - blend) + second[channel] * blend) * lightCosine;
					weight += lightCosine;
				}
				for (auto& channel : color) channel = weight > 0.0f ? channel / weight : 0.0f;
				packed.push_back(PackRadiance(color));
			}
		}
		return packed;
	}

	bool ShelfPack(const std::vector<std::array<int, 2>>& sizes, int width, int height, bool paged, std::vector<std::array<int, 3>>& positions, int& pages) {
		std::vector<std::size_t> order(sizes.size());
		for (std::size_t index = 0; index < order.size(); ++index) order[index] = index;
		std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return sizes[a][1] != sizes[b][1] ? sizes[a][1] > sizes[b][1] : sizes[a][0] > sizes[b][0]; });
		positions.assign(sizes.size(), {0, 0, 0});
		int x = 0, y = 0, shelf = 0, page = 0;
		for (const auto index : order) {
			const int w = sizes[index][0], h = sizes[index][1];
			if (w > width || h > height) return false;
			if (x + w > width) {
				y += shelf;
				x = 0;
				shelf = 0;
			}
			if (y + h > height) {
				if (!paged) return false;
				++page;
				x = y = shelf = 0;
			}
			positions[index] = {x, y, page};
			x += w;
			shelf = std::max(shelf, h);
		}
		pages = sizes.empty() ? 0 : page + 1;
		return true;
	}

	struct ChartLayout {
		std::vector<std::array<float, 2>> corners;
		std::vector<std::uint32_t> charts;
		std::vector<std::array<int, 4>> rectangles;
		float scale = 0.0f;
	};

	struct WeldKey {
		std::int64_t x, y, z;
		bool operator==(const WeldKey& other) const { return x == other.x && y == other.y && z == other.z; }
	};

	struct WeldHash {
		std::size_t operator()(const WeldKey& key) const { return std::hash<std::int64_t>{}(key.x * 73856093ll ^ key.y * 19349663ll ^ key.z * 83492791ll); }
	};

	Vector3 UnitVector(const Vector3& value, const Vector3& fallback) {
		const float length = Math::Length(value);
		return length > 1e-20f && std::isfinite(length) ? Math::Scale(value, 1.0f / length) : fallback;
	}

	struct IndirectTexel {
		std::uint32_t receiver = 0;
		std::uint32_t texel = 0;
		Vector3 position;
		Vector3 normal;
		float radius = 0.0f;
		std::array<float, 3> indirect{};
	};

	std::vector<std::array<float, 3>> FilterIndirect(const std::vector<IndirectTexel>& texels) {
		using namespace Math;
		std::vector<std::array<float, 3>> filtered(texels.size());
		float cell = 0.0f;
		for (const auto& texel : texels) if (std::isfinite(texel.radius)) cell = std::max(cell, texel.radius);
		if (!(cell > 0.0f)) {
			for (std::size_t index = 0; index < texels.size(); ++index) filtered[index] = texels[index].indirect;
			return filtered;
		}
		auto coordinate = [&](float value) { return std::isfinite(value) ? static_cast<std::int64_t>(std::floor(value / cell)) : 0; };
		auto key = [](std::int64_t x, std::int64_t y, std::int64_t z) { return (static_cast<std::uint64_t>(x & 0x1FFFFF) << 42) | (static_cast<std::uint64_t>(y & 0x1FFFFF) << 21) | static_cast<std::uint64_t>(z & 0x1FFFFF); };
		std::vector<std::pair<std::uint64_t, std::uint32_t>> order(texels.size());
		for (std::size_t index = 0; index < texels.size(); ++index) order[index] = {key(coordinate(texels[index].position.x), coordinate(texels[index].position.y), coordinate(texels[index].position.z)), static_cast<std::uint32_t>(index)};
		std::sort(order.begin(), order.end());
		std::unordered_map<std::uint64_t, std::array<std::size_t, 2>> ranges;
		ranges.reserve(order.size() / 8 + 1);
		for (std::size_t start = 0; start < order.size();) {
			std::size_t end = start;
			while (end < order.size() && order[end].first == order[start].first) ++end;
			ranges.emplace(order[start].first, std::array<std::size_t, 2>{start, end});
			start = end;
		}
		std::vector<std::array<std::size_t, 2>> neighbors;
		for (std::size_t start = 0; start < order.size();) {
			const std::size_t end = ranges[order[start].first][1];
			const auto& first = texels[order[start].second].position;
			const std::int64_t cx = coordinate(first.x), cy = coordinate(first.y), cz = coordinate(first.z);
			neighbors.clear();
			for (std::int64_t dz = -1; dz <= 1; ++dz) for (std::int64_t dy = -1; dy <= 1; ++dy) for (std::int64_t dx = -1; dx <= 1; ++dx) {
				const auto found = ranges.find(key(cx + dx, cy + dy, cz + dz));
				if (found != ranges.end()) neighbors.push_back(found->second);
			}
			for (std::size_t entry = start; entry < end; ++entry) {
				const auto& center = texels[order[entry].second];
				auto& result = filtered[order[entry].second];
				result = center.indirect;
				if (!(center.radius > 0.0f) || !std::isfinite(center.radius)) continue;
				const float radiusSquared = center.radius * center.radius;
				const float falloff = 2.0f / radiusSquared;
				const float plane = 4.0f / center.radius;
				double sum[3]{}, total = 0.0;
				for (const auto& range : neighbors) {
					for (std::size_t other = range[0]; other < range[1]; ++other) {
						const auto& sample = texels[order[other].second];
						const Vector3 offset = Subtract(sample.position, center.position);
						const float distanceSquared = Dot(offset, offset);
						if (distanceSquared > radiusSquared) continue;
						float facing = Dot(center.normal, sample.normal);
						if (facing <= 0.0f) continue;
						facing *= facing;
						facing *= facing;
						facing *= facing;
						const float weight = std::exp(-distanceSquared * falloff - std::abs(Dot(center.normal, offset)) * plane) * facing;
						if (!(weight > 0.0f) || !std::isfinite(weight)) continue;
						for (int channel = 0; channel < 3; ++channel) sum[channel] += static_cast<double>(weight) * sample.indirect[channel];
						total += weight;
					}
				}
				if (total > 0.0) for (int channel = 0; channel < 3; ++channel) result[channel] = static_cast<float>(sum[channel] / total);
			}
			start = end;
		}
		return filtered;
	}

	bool LayoutCharts(const MeshData& data, const Math::Matrix4& model, float density, int limit, int& width, int& height, ChartLayout& layout) {
		using namespace Math;
		constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
		constexpr int padding = 2;
		const std::size_t triangleCount = data.indices.size() / 3;
		if (!triangleCount || data.indices.size() % 3 || width < 8 || height < 8 || limit < 8) return false;
		std::vector<Vector3> positions(data.vertices.size());
		std::vector<std::uint32_t> welded(data.vertices.size());
		std::unordered_map<WeldKey, std::uint32_t, WeldHash> weld;
		for (std::size_t index = 0; index < data.vertices.size(); ++index) {
			positions[index] = TransformPoint(model, data.vertices[index].position);
			const WeldKey key{std::llround(static_cast<double>(positions[index].x) * 10000.0), std::llround(static_cast<double>(positions[index].y) * 10000.0), std::llround(static_cast<double>(positions[index].z) * 10000.0)};
			welded[index] = weld.try_emplace(key, static_cast<std::uint32_t>(weld.size())).first->second;
		}
		std::vector<Vector3> normals(triangleCount);
		std::vector<float> areas(triangleCount);
		for (std::size_t triangle = 0; triangle < triangleCount; ++triangle) {
			const auto& a = positions[data.indices[triangle * 3]];
			const auto& b = positions[data.indices[triangle * 3 + 1]];
			const auto& c = positions[data.indices[triangle * 3 + 2]];
			const Vector3 cross = Cross(Subtract(b, a), Subtract(c, a));
			areas[triangle] = Length(cross) * 0.5f;
			normals[triangle] = UnitVector(cross, {});
		}
		auto edgeKey = [&](std::size_t triangle, std::size_t corner) {
			const std::uint64_t a = welded[data.indices[triangle * 3 + corner]], b = welded[data.indices[triangle * 3 + (corner + 1) % 3]];
			return a < b ? (a << 32) | b : (b << 32) | a;
		};
		std::unordered_map<std::uint64_t, std::array<std::uint32_t, 2>> edges;
		edges.reserve(triangleCount * 3);
		for (std::size_t triangle = 0; triangle < triangleCount; ++triangle) {
			for (std::size_t corner = 0; corner < 3; ++corner) {
				auto [entry, inserted] = edges.try_emplace(edgeKey(triangle, corner), std::array<std::uint32_t, 2>{static_cast<std::uint32_t>(triangle), none});
				if (!inserted && entry->second[1] == none && entry->second[0] != triangle) entry->second[1] = static_cast<std::uint32_t>(triangle);
			}
		}
		std::vector<std::uint32_t> order(triangleCount);
		for (std::size_t index = 0; index < triangleCount; ++index) order[index] = static_cast<std::uint32_t>(index);
		std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return areas[a] > areas[b]; });
		layout.charts.assign(triangleCount, none);
		std::vector<Vector3> chartNormals;
		std::vector<std::uint32_t> queue;
		for (const auto seed : order) {
			if (layout.charts[seed] != none) continue;
			const auto chart = static_cast<std::uint32_t>(chartNormals.size());
			const Vector3 seedNormal = normals[seed];
			Vector3 sum = Scale(seedNormal, areas[seed]);
			layout.charts[seed] = chart;
			queue.assign(1, seed);
			for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
				const auto current = queue[cursor];
				for (std::size_t corner = 0; corner < 3; ++corner) {
					const auto found = edges.find(edgeKey(current, corner));
					if (found == edges.end()) continue;
					for (const auto neighbor : found->second) {
						if (neighbor == none || layout.charts[neighbor] != none || areas[neighbor] <= 0.0f || Dot(normals[neighbor], seedNormal) < 0.7f) continue;
						layout.charts[neighbor] = chart;
						queue.push_back(neighbor);
						sum = Add(sum, Scale(normals[neighbor], areas[neighbor]));
					}
				}
			}
			chartNormals.push_back(UnitVector(sum, UnitVector(seedNormal, {0.0f, 0.0f, 1.0f})));
		}
		const std::size_t chartCount = chartNormals.size();
		std::vector<std::array<float, 4>> extents(chartCount, {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()});
		layout.corners.resize(data.indices.size());
		for (std::size_t triangle = 0; triangle < triangleCount; ++triangle) {
			const auto chart = layout.charts[triangle];
			const Vector3& normal = chartNormals[chart];
			const Vector3 tangent = UnitVector(Cross(std::abs(normal.z) > 0.999f ? Vector3{0.0f, 1.0f, 0.0f} : Vector3{0.0f, 0.0f, 1.0f}, normal), {1.0f, 0.0f, 0.0f});
			const Vector3 bitangent = Cross(normal, tangent);
			for (std::size_t corner = 0; corner < 3; ++corner) {
				const auto& position = positions[data.indices[triangle * 3 + corner]];
				const std::array<float, 2> projected{Dot(position, tangent), Dot(position, bitangent)};
				layout.corners[triangle * 3 + corner] = projected;
				auto& extent = extents[chart];
				extent[0] = std::min(extent[0], projected[0]);
				extent[1] = std::min(extent[1], projected[1]);
				extent[2] = std::max(extent[2], projected[0]);
				extent[3] = std::max(extent[3], projected[1]);
			}
		}
		double totalArea = 0.0;
		for (const auto& extent : extents) totalArea += std::max(static_cast<double>(extent[2] - extent[0]), 1e-6) * std::max(static_cast<double>(extent[3] - extent[1]), 1e-6);
		std::vector<std::array<int, 2>> sizes(chartCount);
		std::vector<std::array<int, 3>> placements;
		int pages = 0;
		auto measure = [&](double scale, int maximumWidth, int maximumHeight) {
			for (std::size_t chart = 0; chart < chartCount; ++chart) {
				const double chartWidth = std::ceil((extents[chart][2] - extents[chart][0]) * scale), chartHeight = std::ceil((extents[chart][3] - extents[chart][1]) * scale);
				if (!(chartWidth < maximumWidth) || !(chartHeight < maximumHeight)) return false;
				sizes[chart] = {static_cast<int>(chartWidth) + 1 + padding * 2, static_cast<int>(chartHeight) + 1 + padding * 2};
			}
			return true;
		};
		auto fits = [&](double scale) { return measure(scale, width, height) && ShelfPack(sizes, width, height, false, placements, pages); };
		double low = 0.0;
		if (density > 0.0f && measure(density, limit, limit)) {
			int widest = 8;
			for (const auto& size : sizes) widest = std::max(widest, size[0]);
			std::int64_t bestArea = std::numeric_limits<std::int64_t>::max();
			for (int candidate = widest; candidate <= limit; candidate = std::max(candidate + 1, candidate * 33 / 32)) {
				if (!ShelfPack(sizes, candidate, limit, false, placements, pages)) continue;
				int used = 8;
				for (std::size_t chart = 0; chart < chartCount; ++chart) used = std::max(used, placements[chart][1] + sizes[chart][1]);
				if (static_cast<std::int64_t>(candidate) * used < bestArea) {
					bestArea = static_cast<std::int64_t>(candidate) * used;
					width = candidate;
					height = used;
				}
				if (used <= candidate) break;
			}
			if (bestArea < std::numeric_limits<std::int64_t>::max() && fits(density)) low = density;
		}
		if (!(low > 0.0)) {
			if (density > 0.0f) width = height = limit;
			if (!fits(0.0)) return false;
			double high = std::sqrt(static_cast<double>(width) * height / std::max(totalArea, 1e-12));
			for (int iteration = 0; iteration < 24; ++iteration) {
				const double middle = (low + high) * 0.5;
				if (fits(middle)) low = middle;
				else high = middle;
			}
			if (!(low > 0.0) || !fits(low)) return false;
		}
		layout.scale = static_cast<float>(low);
		layout.rectangles.resize(chartCount);
		for (std::size_t chart = 0; chart < chartCount; ++chart) layout.rectangles[chart] = {placements[chart][0], placements[chart][1], sizes[chart][0], sizes[chart][1]};
		for (std::size_t triangle = 0; triangle < triangleCount; ++triangle) {
			const auto chart = layout.charts[triangle];
			for (std::size_t corner = 0; corner < 3; ++corner) {
				auto& value = layout.corners[triangle * 3 + corner];
				value = {static_cast<float>(placements[chart][0] + padding) + 0.5f + (value[0] - extents[chart][0]) * layout.scale, static_cast<float>(placements[chart][1] + padding) + 0.5f + (value[1] - extents[chart][1]) * layout.scale};
			}
		}
		return true;
	}

	std::array<float, 3> AverageTextureColor(const std::string& path, std::map<std::string, std::array<float, 3>>& cache) {
		if (path.empty()) return {1.0f, 1.0f, 1.0f};
		if (const auto found = cache.find(path); found != cache.end()) return found->second;
		std::array<float, 3> color{1.0f, 1.0f, 1.0f};
		Texture texture(path);
		const auto* image = TextureAccess::Data(texture);
		if (image && image->pixels.size() >= 4) {
			static const auto linear = [] {
				std::array<float, 256> values{};
				for (int value = 0; value < 256; ++value) values[value] = BlendLinear(value / 255.0f);
				return values;
			}();
			double sum[3]{};
			const std::size_t count = image->pixels.size() / 4;
			for (std::size_t pixel = 0; pixel < count; ++pixel) for (int channel = 0; channel < 3; ++channel) sum[channel] += linear[image->pixels[pixel * 4 + channel]];
			for (int channel = 0; channel < 3; ++channel) color[channel] = static_cast<float>(sum[channel] / count);
		}
		cache.emplace(path, color);
		return color;
	}
}

namespace Sapphire {
	bool Scene::BakeLighting(const std::filesystem::path& file) {
		#if defined(SAPPHIRE_NATIVE_METAL_RAYTRACING) || defined(SAPPHIRE_NATIVE_DIRECTX_RAYTRACING)
		using namespace Math;
		using namespace Graphics::RayTracing;
		try {
			UpdateTransforms();
			std::vector<Object*> lightOwners;
			std::vector<TraceLight> lights;
			Detail::CollectStaticLights(objects, lightOwners, lights);
			if (lights.empty()) return false;
			const std::uint64_t fingerprint = Detail::LightingFingerprint(*this);
			std::unique_ptr<Context, void (*)(Context*)> context(CreateContext(), DestroyContext);
			if (!context) return false;
			struct Receiver {
				Object* object;
				const MeshData* data;
				Matrix4 model;
				Matrix4 normal;
				int width;
				int height;
				Detail::ChartLayout layout;
				std::array<int, 3> placement{};
			};
			std::vector<float> positions;
			std::vector<std::uint32_t> indices;
			std::vector<TriangleSurface> triangles;
			std::vector<std::array<float, 4>> emissions;
			std::vector<Receiver> receivers;
			std::map<std::string, std::array<float, 3>> textureColors;
			for (const auto& object : objects) {
				if (object->deleteRequested) continue;
				auto* mesh = object->GetComponent<Mesh>();
				if (!mesh || mesh->vertexAnimated) continue;
				const auto& data = Detail::BakeSource(*object, *mesh);
				if (data.indices.empty() || data.indices.size() % 3 || !data.skinWeights.empty()) continue;
				bool validIndices = true;
				for (const auto index : data.indices) validIndices = validIndices && index < data.vertices.size();
				if (!validIndices) continue;
				const Matrix4 model = Model(object->transform);
				const std::size_t instanceCount = mesh->instanced ? mesh->instances.size() : 1;
				bool lit = false;
				for (std::size_t instance = 0; instance < instanceCount; ++instance) {
					const Matrix4 world = mesh->instanced ? Multiply(model, Model(Transform{mesh->instances[instance].position, mesh->instances[instance].rotation, mesh->instances[instance].scale})) : model;
					for (std::size_t offset = 0; offset < data.indices.size(); offset += 3) {
						const auto materialIndex = mesh->MaterialIndexAt(offset);
						if (materialIndex >= mesh->MaterialCount()) continue;
						const auto& material = mesh->GetMaterial(materialIndex);
						if (material.transparent || material.HasShaderModifiers()) continue;
						lit = lit || !material.unlit;
						if (indices.size() + 3 > UINT32_MAX) return false;
						Vector3 corners[3];
						for (std::size_t corner = 0; corner < 3; ++corner) {
							corners[corner] = TransformPoint(world, data.vertices[data.indices[offset + corner]].position);
							indices.push_back(static_cast<std::uint32_t>(indices.size()));
							positions.insert(positions.end(), {corners[corner].x, corners[corner].y, corners[corner].z});
						}
						const auto normal = Detail::UnitVector(Cross(Subtract(corners[1], corners[0]), Subtract(corners[2], corners[0])), {0.0f, 0.0f, 1.0f});
						const auto texture = Detail::AverageTextureColor(material.baseTexturePath, textureColors);
						TriangleSurface triangle{};
						triangle.normal[0] = normal.x;
						triangle.normal[1] = normal.y;
						triangle.normal[2] = normal.z;
						triangle.diffuse[0] = material.unlit ? 0.0f : std::clamp(material.baseColor.x * texture[0], 0.0f, 1.0f);
						triangle.diffuse[1] = material.unlit ? 0.0f : std::clamp(material.baseColor.y * texture[1], 0.0f, 1.0f);
						triangle.diffuse[2] = material.unlit ? 0.0f : std::clamp(material.baseColor.z * texture[2], 0.0f, 1.0f);
						triangle.parameters[0] = std::clamp(material.roughness, 0.045f, 1.0f);
						triangle.parameters[1] = std::clamp(material.metallic, 0.0f, 1.0f);
						triangle.emission[0] = std::isfinite(material.emissive.x) ? std::max(material.emissive.x, 0.0f) : 0.0f;
						triangle.emission[1] = std::isfinite(material.emissive.y) ? std::max(material.emissive.y, 0.0f) : 0.0f;
						triangle.emission[2] = std::isfinite(material.emissive.z) ? std::max(material.emissive.z, 0.0f) : 0.0f;
						triangles.push_back(triangle);
						emissions.push_back({std::max(material.baseColor.x * texture[0], 0.0f), std::max(material.baseColor.y * texture[1], 0.0f), std::max(material.baseColor.z * texture[2], 0.0f), material.unlit ? 1.0f : 0.0f});
					}
				}
				if (!lit || mesh->instanced || !object->renderStatic) continue;
				if (object->mapResolution > 0 && (object->mapResolution < 8 || object->mapResolution > 16384)) continue;
				Receiver receiver{object.get(), &data, model, NormalMatrix(object->transform), object->mapResolution, object->mapResolution, {}};
				receivers.push_back(std::move(receiver));
			}
			const int automaticResolution = std::clamp(mapResolution, 8, 16384);
			const float density = std::isfinite(mapDensity) && mapDensity > 0.0f ? mapDensity : 64.0f;
			receivers.erase(std::remove_if(receivers.begin(), receivers.end(), [&](Receiver& receiver) {
				const bool automatic = receiver.width <= 0;
				if (automatic) receiver.width = receiver.height = 8;
				int limit = automatic ? automaticResolution : receiver.width;
				while (!Detail::LayoutCharts(*receiver.data, receiver.model, automatic ? density : 0.0f, limit, receiver.width, receiver.height, receiver.layout)) {
					if (limit >= 16384) return true;
					limit = std::min(limit * 2, 16384);
					receiver.width = receiver.height = limit;
				}
				return false;
			}), receivers.end());
			if (indices.empty() || receivers.empty()) return false;
			std::unique_ptr<Geometry, void (*)(Geometry*)> geometry(CreateGeometry(context.get(), positions.data(), positions.size() / 3, indices.data(), indices.size()), DestroyGeometry);
			if (!geometry) return false;
			int pageLimit = 4096;
			std::vector<std::array<int, 2>> regionSizes;
			for (const auto& receiver : receivers) {
				regionSizes.push_back({receiver.width, receiver.height});
				pageLimit = std::max({pageLimit, receiver.width, receiver.height});
			}
			std::vector<std::array<int, 3>> regionPlacements;
			int pageCount = 0;
			if (!Detail::ShelfPack(regionSizes, pageLimit, pageLimit, true, regionPlacements, pageCount)) return false;
			std::vector<std::shared_ptr<LightingPage>> pages(static_cast<std::size_t>(pageCount));
			std::vector<int> pageExtents(pages.size(), 0);
			for (std::size_t index = 0; index < receivers.size(); ++index) {
				receivers[index].placement = regionPlacements[index];
				auto& extent = pageExtents[regionPlacements[index][2]];
				extent = std::max({extent, regionPlacements[index][0] + receivers[index].width, regionPlacements[index][1] + receivers[index].height});
			}
			for (std::size_t index = 0; index < pages.size(); ++index) {
				int size = 8;
				while (size < pageExtents[index]) size *= 2;
				pages[index] = std::make_shared<LightingPage>();
				pages[index]->resolution = size;
				pages[index]->irradiance.assign(static_cast<std::size_t>(size) * size, 0u);
				pages[index]->shadowMask.assign(static_cast<std::size_t>(size) * size, 0u);
			}
			constexpr std::size_t batchSize = 65536;
			std::vector<SurfaceSample> samples;
			std::vector<std::size_t> targets;
			std::vector<LightingResult> results(batchSize);
			samples.reserve(batchSize);
			targets.reserve(batchSize);
			std::uint32_t seed = 0x9E3779B9u;
			std::vector<std::pair<Object*, std::shared_ptr<BakedLighting>>> completed;
			struct ReceiverTexels {
				std::vector<std::int32_t> charts;
				std::vector<std::array<float, 3>> irradiance;
				std::vector<std::array<float, 4>> mask;
			};
			constexpr float indirectRadius = 6.0f;
			std::vector<ReceiverTexels> baked(receivers.size());
			std::vector<Detail::IndirectTexel> indirectTexels;
			auto flush = [&]() {
				if (samples.empty()) return true;
				seed = seed * 747796405u + 2891336453u;
				if (!TraceLighting(context.get(), geometry.get(), samples.data(), samples.size(), triangles.data(), triangles.size(), lights.data(), lights.size(), 128, seed, results.data())) return false;
				for (std::size_t sample = 0; sample < samples.size(); ++sample) {
					auto& entry = indirectTexels[targets[sample]];
					auto& texels = baked[entry.receiver];
					for (int channel = 0; channel < 3; ++channel) {
						const float indirect = std::isfinite(results[sample].indirect[channel]) ? std::max(results[sample].indirect[channel], 0.0f) : 0.0f;
						const float total = std::isfinite(results[sample].radiance[channel]) ? results[sample].radiance[channel] : 0.0f;
						texels.irradiance[entry.texel][channel] = std::max(total - indirect, 0.0f);
						entry.indirect[channel] = indirect;
					}
					for (int channel = 0; channel < 4; ++channel) texels.mask[entry.texel][channel] = results[sample].mask[channel];
				}
				samples.clear();
				targets.clear();
				return true;
			};
			for (std::size_t receiverIndex = 0; receiverIndex < receivers.size(); ++receiverIndex) {
				const auto& receiver = receivers[receiverIndex];
				const int width = receiver.width, height = receiver.height;
				const std::size_t texelCount = static_cast<std::size_t>(width) * height;
				auto& texels = baked[receiverIndex];
				texels.charts.assign(texelCount, -1);
				texels.irradiance.assign(texelCount, {});
				texels.mask.assign(texelCount, {});
				const auto& data = *receiver.data;
				const auto& layout = receiver.layout;
				const float offset = std::min(0.25f / layout.scale, 0.02f);
				const float radius = indirectRadius / layout.scale;
				for (int pass = 0; pass < 2; ++pass) {
					for (std::size_t triangle = 0; triangle < data.indices.size() / 3; ++triangle) {
						const auto& c0 = layout.corners[triangle * 3];
						const auto& c1 = layout.corners[triangle * 3 + 1];
						const auto& c2 = layout.corners[triangle * 3 + 2];
						auto edge = [](const std::array<float, 2>& a, const std::array<float, 2>& b, float x, float y) { return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]); };
						const float area = edge(c0, c1, c2[0], c2[1]);
						if (std::abs(area) < 1e-9f) continue;
						const float lengths[3] = {std::hypot(c2[0] - c1[0], c2[1] - c1[1]), std::hypot(c0[0] - c2[0], c0[1] - c2[1]), std::hypot(c1[0] - c0[0], c1[1] - c0[1])};
						const auto& rectangle = layout.rectangles[layout.charts[triangle]];
						const int minimumX = std::max(static_cast<int>(std::floor(std::min({c0[0], c1[0], c2[0]}))) - 1, rectangle[0]);
						const int maximumX = std::min(static_cast<int>(std::ceil(std::max({c0[0], c1[0], c2[0]}))) + 1, std::min(rectangle[0] + rectangle[2], width) - 1);
						const int minimumY = std::max(static_cast<int>(std::floor(std::min({c0[1], c1[1], c2[1]}))) - 1, rectangle[1]);
						const int maximumY = std::min(static_cast<int>(std::ceil(std::max({c0[1], c1[1], c2[1]}))) + 1, std::min(rectangle[1] + rectangle[3], height) - 1);
						Vector3 world[3], normals[3];
						for (std::size_t corner = 0; corner < 3; ++corner) {
							const auto& vertex = data.vertices[data.indices[triangle * 3 + corner]];
							world[corner] = TransformPoint(receiver.model, vertex.position);
							normals[corner] = TransformNormal(receiver.normal, vertex.normal);
						}
						const Vector3 geometric = Detail::UnitVector(Cross(Subtract(world[1], world[0]), Subtract(world[2], world[0])), {0.0f, 0.0f, 1.0f});
						for (int y = minimumY; y <= maximumY; ++y) {
							for (int x = minimumX; x <= maximumX; ++x) {
								const std::size_t texel = static_cast<std::size_t>(y) * width + x;
								if (texels.charts[texel] >= 0) continue;
								const float px = x + 0.5f, py = y + 0.5f;
								float weights[3] = {edge(c1, c2, px, py) / area, edge(c2, c0, px, py) / area, edge(c0, c1, px, py) / area};
								bool inside = true;
								for (int corner = 0; corner < 3; ++corner) {
									if (pass == 0) inside = inside && weights[corner] >= 0.0f;
									else inside = inside && weights[corner] * std::abs(area) / std::max(lengths[corner], 1e-6f) >= -0.75f;
								}
								if (!inside) continue;
								float total = 0.0f;
								for (auto& weight : weights) {
									weight = std::max(weight, 0.0f);
									total += weight;
								}
								if (total <= 0.0f) continue;
								Vector3 position{}, normal{};
								for (int corner = 0; corner < 3; ++corner) {
									position = Add(position, Scale(world[corner], weights[corner] / total));
									normal = Add(normal, Scale(normals[corner], weights[corner] / total));
								}
								normal = Detail::UnitVector(normal, geometric);
								const Vector3 side = Dot(normal, geometric) < 0.0f ? Scale(geometric, -1.0f) : geometric;
								position = Add(position, Scale(side, offset));
								SurfaceSample sample{};
								sample.position[0] = position.x; sample.position[1] = position.y; sample.position[2] = position.z;
								sample.normal[0] = normal.x; sample.normal[1] = normal.y; sample.normal[2] = normal.z;
								texels.charts[texel] = static_cast<std::int32_t>(layout.charts[triangle]);
								indirectTexels.push_back({static_cast<std::uint32_t>(receiverIndex), static_cast<std::uint32_t>(texel), position, normal, radius, {}});
								samples.push_back(sample);
								targets.push_back(indirectTexels.size() - 1);
								if (samples.size() == batchSize && !flush()) return false;
							}
						}
					}
				}
			}
			if (!flush()) return false;
			const auto filtered = Detail::FilterIndirect(indirectTexels);
			for (std::size_t index = 0; index < indirectTexels.size(); ++index) {
				auto& target = baked[indirectTexels[index].receiver].irradiance[indirectTexels[index].texel];
				for (int channel = 0; channel < 3; ++channel) target[channel] += filtered[index][channel];
			}
			std::vector<Detail::IndirectTexel>().swap(indirectTexels);
			for (std::size_t receiverIndex = 0; receiverIndex < receivers.size(); ++receiverIndex) {
				const auto& receiver = receivers[receiverIndex];
				const auto& layout = receiver.layout;
				const int width = receiver.width, height = receiver.height;
				auto& texelCharts = baked[receiverIndex].charts;
				auto& irradiance = baked[receiverIndex].irradiance;
				auto& mask = baked[receiverIndex].mask;
				for (int iteration = 0; iteration < 4; ++iteration) {
					std::vector<std::pair<std::size_t, std::int32_t>> filled;
					for (int y = 0; y < height; ++y) {
						for (int x = 0; x < width; ++x) {
							const std::size_t texel = static_cast<std::size_t>(y) * width + x;
							if (texelCharts[texel] >= 0) continue;
							std::array<float, 3> color{};
							std::array<float, 4> visibility{};
							int count = 0;
							std::int32_t chart = -1;
							for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
								const int nx = x + dx, ny = y + dy;
								if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
								const std::size_t neighbor = static_cast<std::size_t>(ny) * width + nx;
								if (texelCharts[neighbor] < 0) continue;
								for (int channel = 0; channel < 3; ++channel) color[channel] += irradiance[neighbor][channel];
								for (int channel = 0; channel < 4; ++channel) visibility[channel] += mask[neighbor][channel];
								chart = texelCharts[neighbor];
								++count;
							}
							if (!count) continue;
							for (auto& channel : color) channel /= count;
							for (auto& channel : visibility) channel /= count;
							irradiance[texel] = color;
							mask[texel] = visibility;
							filled.emplace_back(texel, chart);
						}
					}
					if (filled.empty()) break;
					for (const auto& [texel, chart] : filled) texelCharts[texel] = chart;
				}
				auto& page = *pages[receiver.placement[2]];
				for (int y = 0; y < height; ++y) {
					for (int x = 0; x < width; ++x) {
						const std::size_t texel = static_cast<std::size_t>(y) * width + x;
						const std::size_t target = static_cast<std::size_t>(receiver.placement[1] + y) * page.resolution + receiver.placement[0] + x;
						page.irradiance[target] = Detail::PackUnsignedFloat(irradiance[texel][0], 6) | (Detail::PackUnsignedFloat(irradiance[texel][1], 6) << 11) | (Detail::PackUnsignedFloat(irradiance[texel][2], 5) << 22);
						std::uint32_t packed = 0;
						for (int channel = 0; channel < 4; ++channel) packed |= static_cast<std::uint32_t>(std::lround(std::clamp(std::isfinite(mask[texel][channel]) ? mask[texel][channel] : 0.0f, 0.0f, 1.0f) * 255.0f)) << (channel * 8);
						page.shadowMask[target] = packed;
					}
				}
				baked[receiverIndex] = {};
				auto bake = std::make_shared<BakedLighting>();
				bake->page = pages[receiver.placement[2]];
				bake->triangleUVs.resize(layout.corners.size());
				for (std::size_t corner = 0; corner < layout.corners.size(); ++corner) bake->triangleUVs[corner] = {(receiver.placement[0] + layout.corners[corner][0]) / page.resolution, (receiver.placement[1] + layout.corners[corner][1]) / page.resolution};
				completed.emplace_back(receiver.object, std::move(bake));
			}
			std::vector<std::shared_ptr<const ReflectionCapture>> captures;
			int captureResolution = 4;
			while (captureResolution * 2 <= std::clamp(reflectionResolution, 4, 1024)) captureResolution *= 2;
			const int captureLevels = Detail::CaptureLevels(captureResolution);
			const std::size_t faceTexels = static_cast<std::size_t>(captureResolution) * captureResolution;
			for (const auto& object : objects) {
				const auto* probe = object->deleteRequested ? nullptr : object->GetComponent<ReflectionProbe>();
				if (!probe) continue;
				const Vector3 center = object->transform.position;
				const Vector3 extent{std::abs(probe->size.x) * 0.5f, std::abs(probe->size.y) * 0.5f, std::abs(probe->size.z) * 0.5f};
				if (!std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z) || !std::isfinite(extent.x) || !std::isfinite(extent.y) || !std::isfinite(extent.z) || extent.x <= 0.0f || extent.y <= 0.0f || extent.z <= 0.0f) continue;
				std::vector<std::array<float, 3>> radiance(faceTexels * 6);
				samples.clear();
				targets.clear();
				for (std::size_t texel = 0; texel < radiance.size(); ++texel) {
					const int face = static_cast<int>(texel / faceTexels);
					const int y = static_cast<int>(texel % faceTexels / captureResolution), x = static_cast<int>(texel % captureResolution);
					const Vector3 direction = Detail::CubeDirection(face, (x + 0.5f) / captureResolution * 2.0f - 1.0f, (y + 0.5f) / captureResolution * 2.0f - 1.0f);
					samples.push_back({{center.x, center.y, center.z, 1.0f}, {direction.x, direction.y, direction.z, 0.0f}});
					targets.push_back(texel);
					if (samples.size() < batchSize && texel + 1 < radiance.size()) continue;
					seed = seed * 747796405u + 2891336453u;
					if (!TraceLighting(context.get(), geometry.get(), samples.data(), samples.size(), triangles.data(), triangles.size(), lights.data(), lights.size(), 128, seed, results.data())) return false;
					for (std::size_t sample = 0; sample < samples.size(); ++sample) {
						const auto& result = results[sample];
						std::array<float, 3> color{};
						std::uint32_t primitive = 0;
						std::memcpy(&primitive, &result.mask[0], sizeof(primitive));
						if (result.mask[1] > 0.5f && primitive < triangles.size()) {
							const auto& emission = emissions[primitive];
							const auto& surface = triangles[primitive];
							const float metallic = surface.parameters[1];
							const bool front = surface.normal[0] * samples[sample].normal[0] + surface.normal[1] * samples[sample].normal[1] + surface.normal[2] * samples[sample].normal[2] < 0.0f;
							for (int channel = 0; channel < 3; ++channel) {
								const float reflectance = 0.04f * (1.0f - metallic) + surface.diffuse[channel] * metallic;
								color[channel] = (emission[3] > 0.5f ? emission[channel] : (1.0f - reflectance) * (1.0f - metallic) * surface.diffuse[channel] * result.radiance[channel]) + (front ? surface.emission[channel] : 0.0f);
							}
						}
						radiance[targets[sample]] = color;
					}
					samples.clear();
					targets.clear();
				}
				auto capture = std::make_shared<ReflectionCapture>();
				capture->center = center;
				capture->extent = extent;
				capture->resolution = captureResolution;
				capture->levels = captureLevels;
				double weighted = 0.0, total = 0.0;
				for (std::size_t texel = 0; texel < radiance.size(); ++texel) {
					const float u = (static_cast<int>(texel % captureResolution) + 0.5f) / captureResolution * 2.0f - 1.0f;
					const float v = (static_cast<int>(texel % faceTexels / captureResolution) + 0.5f) / captureResolution * 2.0f - 1.0f;
					const double weight = 1.0 / std::pow(1.0 + u * u + v * v, 1.5);
					weighted += weight * (0.2126 * radiance[texel][0] + 0.7152 * radiance[texel][1] + 0.0722 * radiance[texel][2]);
					total += weight;
				}
				capture->brightness = total > 0.0 && std::isfinite(weighted) ? static_cast<float>(weighted / total) : 0.0f;
				SurfaceSample axes[6]{};
				LightingResult axisLight[6]{};
				for (int axis = 0; axis < 6; ++axis) {
					axes[axis].position[0] = center.x; axes[axis].position[1] = center.y; axes[axis].position[2] = center.z;
					axes[axis].normal[axis / 2] = axis % 2 ? -1.0f : 1.0f;
					axes[axis].normal[3] = 1.0f;
				}
				seed = seed * 747796405u + 2891336453u;
				if (!TraceLighting(context.get(), geometry.get(), axes, 6, triangles.data(), triangles.size(), lights.data(), lights.size(), 1024, seed, axisLight)) return false;
				for (int channel = 0; channel < 3; ++channel) {
					float mean = 0.0f;
					for (int axis = 0; axis < 6; ++axis) mean += axisLight[axis].radiance[channel] / 6.0f;
					capture->irradiance[channel] = mean;
					for (int axis = 0; axis < 3; ++axis) capture->irradiance[(axis + 1) * 3 + channel] = (axisLight[axis * 2].radiance[channel] - axisLight[axis * 2 + 1].radiance[channel]) * 0.5f;
				}
				for (auto& value : capture->irradiance) if (!std::isfinite(value)) value = 0.0f;
				capture->texels = Detail::PrefilterCapture(radiance, captureResolution, captureLevels);
				captures.push_back(std::move(capture));
			}
			std::vector<std::pair<std::uint32_t, std::shared_ptr<BakedLighting>>> saved;
			for (const auto& entry : completed) {
				for (std::size_t index = 0; index < objects.size(); ++index) if (objects[index].get() == entry.first) saved.emplace_back(static_cast<std::uint32_t>(index), entry.second);
			}
			if (!Detail::SaveLighting(file, fingerprint, pages, saved, captures)) return false;
			ClearLighting();
			reflectionCaptures = captures;
			for (const auto& entry : completed) entry.first->SetBakedLighting(entry.second);
			if (!CaptureLightingState()) {
				ClearLighting();
				return false;
			}
			return true;
		}
		catch (...) { return false; }
		#else
		return false;
		#endif
	}
}

namespace Sapphire {
	bool Scene::LoadLighting(const std::filesystem::path& path) {
		try {
			std::ifstream file(path, std::ios::binary | std::ios::ate);
			if (!file) return false;
			const auto length = file.tellg();
			if (length < 16) return false;
			std::uint64_t remaining = static_cast<std::uint64_t>(length);
			file.seekg(0);
			auto read = [&](void* destination, std::uint64_t size) {
				if (size > remaining) return false;
				file.read(static_cast<char*>(destination), static_cast<std::streamsize>(size));
				if (!file) return false;
				remaining -= size;
				return true;
			};
			char magic[4];
			std::uint64_t stored = 0;
			std::uint32_t pageCount = 0;
			UpdateTransforms();
			if (!read(magic, sizeof(magic)) || std::memcmp(magic, "SBL7", 4) || !read(&stored, sizeof(stored)) || stored != Detail::LightingFingerprint(*this) || !read(&pageCount, sizeof(pageCount))) return false;
			std::vector<std::shared_ptr<LightingPage>> pages;
			for (std::uint32_t index = 0; index < pageCount; ++index) {
				std::uint32_t resolution = 0;
				if (!read(&resolution, sizeof(resolution)) || resolution < 8 || resolution > 16384) return false;
				const std::uint64_t texels = static_cast<std::uint64_t>(resolution) * resolution;
				if (texels * sizeof(std::uint32_t) * 2 > remaining) return false;
				auto page = std::make_shared<LightingPage>();
				page->resolution = static_cast<int>(resolution);
				page->irradiance.resize(static_cast<std::size_t>(texels));
				page->shadowMask.resize(static_cast<std::size_t>(texels));
				if (!read(page->irradiance.data(), texels * sizeof(std::uint32_t)) || !read(page->shadowMask.data(), texels * sizeof(std::uint32_t))) return false;
				pages.push_back(std::move(page));
			}
			std::uint32_t count = 0;
			if (!read(&count, sizeof(count)) || count > objects.size()) return false;
			std::vector<std::pair<Object*, std::shared_ptr<BakedLighting>>> completed;
			for (std::uint32_t record = 0; record < count; ++record) {
				std::uint32_t objectIndex = 0, pageIndex = 0;
				std::uint64_t uvCount = 0;
				if (!read(&objectIndex, sizeof(objectIndex)) || !read(&pageIndex, sizeof(pageIndex)) || !read(&uvCount, sizeof(uvCount)) || objectIndex >= objects.size() || pageIndex >= pages.size()) return false;
				Object* object = objects[objectIndex].get();
				const auto* mesh = object->GetComponent<Mesh>();
				if (!mesh || !object->renderStatic || uvCount != Detail::BakeSource(*object, *mesh).indices.size() || uvCount > remaining / sizeof(std::array<float, 2>)) return false;
				auto bake = std::make_shared<BakedLighting>();
				bake->page = pages[pageIndex];
				bake->triangleUVs.resize(static_cast<std::size_t>(uvCount));
				if (!read(bake->triangleUVs.data(), uvCount * sizeof(std::array<float, 2>))) return false;
				for (const auto& uv : bake->triangleUVs) for (const float component : uv) if (!std::isfinite(component) || component < 0.0f || component > 1.0f) return false;
				completed.emplace_back(object, std::move(bake));
			}
			std::uint32_t captureCount = 0;
			if (!read(&captureCount, sizeof(captureCount)) || captureCount > 4096) return false;
			std::vector<std::shared_ptr<const ReflectionCapture>> captures;
			for (std::uint32_t index = 0; index < captureCount; ++index) {
				float bounds[7];
				std::uint32_t size[2];
				std::array<float, 12> irradiance{};
				if (!read(bounds, sizeof(bounds)) || !read(irradiance.data(), irradiance.size() * sizeof(float)) || !read(size, sizeof(size))) return false;
				for (const float value : irradiance) if (!std::isfinite(value)) return false;
				for (const float value : bounds) if (!std::isfinite(value)) return false;
				if (size[0] < 4 || size[0] > 1024 || (size[0] & (size[0] - 1)) || size[1] != static_cast<std::uint32_t>(Detail::CaptureLevels(static_cast<int>(size[0])))) return false;
				if (bounds[3] <= 0.0f || bounds[4] <= 0.0f || bounds[5] <= 0.0f || bounds[6] < 0.0f || (!captures.empty() && size[0] != static_cast<std::uint32_t>(captures.front()->resolution))) return false;
				const std::size_t texels = Detail::CaptureTexels(static_cast<int>(size[0]), static_cast<int>(size[1]));
				if (texels * sizeof(std::uint32_t) > remaining) return false;
				auto capture = std::make_shared<ReflectionCapture>();
				capture->center = {bounds[0], bounds[1], bounds[2]};
				capture->extent = {bounds[3], bounds[4], bounds[5]};
				capture->brightness = bounds[6];
				capture->irradiance = irradiance;
				capture->resolution = static_cast<int>(size[0]);
				capture->levels = static_cast<int>(size[1]);
				capture->texels.resize(texels);
				if (!read(capture->texels.data(), texels * sizeof(std::uint32_t))) return false;
				captures.push_back(std::move(capture));
			}
			if (remaining) return false;
			ClearLighting();
			reflectionCaptures = std::move(captures);
			for (const auto& entry : completed) entry.first->SetBakedLighting(entry.second);
			if (!CaptureLightingState()) {
				ClearLighting();
				return false;
			}
			return true;
		}
		catch (...) { return false; }
	}

	bool Scene::CaptureLightingState() {
		try {
			lightingMeshes.clear();
			lightingLights.clear();
			lightingChannels.clear();
			std::vector<Object*> owners;
			std::vector<Graphics::RayTracing::TraceLight> lights;
			Detail::CollectStaticLights(objects, owners, lights);
			for (std::size_t index = 0; index < owners.size(); ++index) {
				auto* object = owners[index];
				lightingLights.push_back({object, *object->GetComponent<Light>(), object->transform.position, object->transform.rotation});
				lightingChannels[object] = lights[index].shape[3] > 0.5f && lights[index].flags[2] < 4u ? static_cast<int>(lights[index].flags[2]) : -1;
			}
			for (const auto& object : objects) {
				if (object->deleteRequested || !object->bakedLighting) continue;
				const auto* mesh = object->GetComponent<Mesh>();
				if (!mesh || mesh->revision != object->bakedLighting->attachedRevision) continue;
				LightingMeshState state{};
				state.object = object.get();
				state.mesh = mesh;
				state.revision.Set(*mesh);
				state.position = object->transform.position;
				state.rotation = object->transform.rotation;
				state.scale = TransformAccess::Scale(object->transform);
				lightingMeshes.push_back(state);
			}
			hasLightingState = !lightingMeshes.empty();
			if (!hasLightingState) {
				lightingLights.clear();
				lightingChannels.clear();
			}
			return hasLightingState;
		}
		catch (...) { return false; }
	}

	bool Scene::ValidateLighting() {
		if (!hasLightingState) return false;
		auto same = [](const Vector3& a, const Vector3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
		bool valid = true;
		for (const auto& state : lightingMeshes) {
			auto* object = state.object;
			const auto* mesh = object->GetComponent<Mesh>();
			valid = object->renderStatic && mesh == state.mesh && state.revision.Matches(*mesh) && same(object->transform.position, state.position) && same(object->transform.rotation, state.rotation) && same(TransformAccess::Scale(object->transform), state.scale);
			if (!valid) break;
		}
		for (std::size_t index = 0; valid && index < lightingLights.size(); ++index) {
			const auto& state = lightingLights[index];
			const auto* light = state.object->GetComponent<Light>();
			valid = light && light->LightingKey() == state.light.LightingKey() && same(state.object->transform.position, state.position) && same(state.object->transform.rotation, state.rotation);
		}
		if (!valid) ClearLighting();
		return valid;
	}
}
