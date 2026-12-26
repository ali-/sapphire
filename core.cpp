#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <any>
#include <limits>
#include <locale>
#include <cmath>
#include <complex>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <map>
#include <string>
#include <string_view>
#include <sstream>
#include <set>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <utility>
#include <stdexcept>

namespace Sapphire {
	class Object;
	class Scene;

	std::filesystem::path ResourceDirectory() {
		const char* base = SDL_GetBasePath();
		if (!base) return {};
		#if defined(SDL_PLATFORM_IOS)
		return std::filesystem::path(base) / "assets";
		#else
		return std::filesystem::path(base) / ".." / "resources";
		#endif
	}

	namespace Screen {
		inline int height = 720;
		inline int width = 1280;
	};

	namespace Time {
		inline float deltaTime = 0.0f;
		inline float fixedDeltaTime = 1.0f / 60.0f;
		inline float interpolationAlpha = 0.0f;
	}

	namespace Math {
		inline constexpr float degreesToRadians = 0.01745329252f;
	}

	struct Vector3 {
		float x = 0.0f;
		float y = 0.0f;
		float z = 0.0f;

		std::string String() const {
			std::ostringstream oss;
			oss << std::fixed << std::setprecision(2) << x << ", " << y << ", " << z;
			return oss.str();
		}

		Vector3 operator*(float scalar) const {
			return {x * scalar, y * scalar, z * scalar};
		}

		Vector3& operator+=(const Vector3& other) {
			x += other.x;
			y += other.y;
			z += other.z;
			return *this;
		}
	};

	struct Vector4 {
		float x = 0.0f;
		float y = 0.0f;
		float z = 0.0f;
		float w = 0.0f;
	};

	struct BonePose {
		Vector3 position;
		Vector4 rotation{0.0f, 0.0f, 0.0f, 1.0f};
		Vector3 scale{1.0f, 1.0f, 1.0f};
	};

	struct Ray {
		Vector3 origin;
		Vector3 direction;
	};

	struct Transform {
		Vector3 position;
		Vector3 rotation;
		Vector3 scale{1.0f, 1.0f, 1.0f};
		Vector3 localPosition;
		Vector3 localRotation;
		Vector3 localScale{1.0f, 1.0f, 1.0f};
		Transform() = default;
		Transform(Vector3 position, Vector3 rotation = {}, Vector3 scale = {1.0f, 1.0f, 1.0f}, Vector3 localPosition = {}, Vector3 localRotation = {}, Vector3 localScale = {1.0f, 1.0f, 1.0f}) : position(position), rotation(rotation), scale(scale), localPosition(localPosition), localRotation(localRotation), localScale(localScale) {}

		Vector3 Forward() const {
			const float pitch = rotation.x * Math::degreesToRadians;
			const float roll = rotation.y * Math::degreesToRadians;
			const float yaw = rotation.z * Math::degreesToRadians;
			const float cosinePitch = std::cos(pitch), sinePitch = std::sin(pitch), cosineRoll = std::cos(roll), sineRoll = std::sin(roll), cosineYaw = std::cos(yaw), sineYaw = std::sin(yaw);
			return {sineYaw * cosinePitch - cosineYaw * sineRoll * sinePitch, -sineYaw * sineRoll * sinePitch - cosineYaw * cosinePitch, -cosineRoll * sinePitch};
		}
		private:
			Vector3 importedScale{1.0f, 1.0f, 1.0f};
			friend class Object;
			friend struct TransformAccess;

	};

	struct TransformAccess {
		static Vector3 Scale(const Transform& transform) { return {transform.scale.x * transform.importedScale.x, transform.scale.y * transform.importedScale.y, transform.scale.z * transform.importedScale.z}; }
		static void SetScale(Transform& transform, Vector3 scale) { transform.importedScale = {1.0f, 1.0f, 1.0f}; transform.scale = scale; }
	};

	namespace Math {
		struct Matrix4 {
			float values[16]{};
		};

		struct Bounds {
			Vector3 minimum;
			Vector3 maximum;
		};

		Vector3 Subtract(const Vector3& a, const Vector3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

		float Dot(const Vector3& left, const Vector3& right) {
			return left.x * right.x + left.y * right.y + left.z * right.z;
		}

		Vector3 Add(const Vector3& left, const Vector3& right) {
			return {left.x + right.x, left.y + right.y, left.z + right.z};
		}

		Vector3 Scale(const Vector3& value, float scalar) {
			return value * scalar;
		}

		Vector3 Cross(const Vector3& left, const Vector3& right) {
			return {left.y * right.z - left.z * right.y, left.z * right.x - left.x * right.z, left.x * right.y - left.y * right.x};
		}

		Vector3 Normalize(const Vector3& value) {
			const float length = std::sqrt(Dot(value, value));
			return length > 0.0001f ? Scale(value, 1.0f / length) : Vector3{};
		}

		void GetRotationAxes(const Vector3& rotation, Vector3 (&axes)[3]) {
			const float x = rotation.x * Math::degreesToRadians;
			const float y = rotation.y * Math::degreesToRadians;
			const float z = rotation.z * Math::degreesToRadians;
			const float cx = std::cos(x), sx = std::sin(x), cy = std::cos(y), sy = std::sin(y), cz = std::cos(z), sz = std::sin(z);
			axes[0] = {cz * cy, sz * cy, -sy};
			axes[1] = {cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx};
			axes[2] = {cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx};
		}

		void GetAxes(const Transform& transform, Vector3 (&axes)[3]) { GetRotationAxes(transform.rotation, axes); }

		Vector3 RotationFromAxes(const Vector3 (&axes)[3]) {
			const float roll = std::asin(std::clamp(-axes[0].z, -1.0f, 1.0f));
			const float cosineRoll = std::cos(roll);
			const float pitch = std::abs(cosineRoll) > 0.0001f ? std::atan2(axes[1].z, axes[2].z) : std::atan2(-axes[2].y, axes[1].y);
			const float yaw = std::abs(cosineRoll) > 0.0001f ? std::atan2(axes[0].y, axes[0].x) : 0.0f;
			return {pitch / degreesToRadians, roll / degreesToRadians, yaw / degreesToRadians};
		}

		Vector3 ComposeRotation(const Vector3& parent, const Vector3& local, const Vector3* preparedParentAxes = nullptr) {
			Vector3 computedParentAxes[3];
			Vector3 localAxes[3];
			if (!preparedParentAxes) GetRotationAxes(parent, computedParentAxes);
			const Vector3* parentAxes = preparedParentAxes ? preparedParentAxes : computedParentAxes;
			GetRotationAxes(local, localAxes);
			Vector3 axes[3];
			for (int index = 0; index < 3; ++index) axes[index] = Add(Scale(parentAxes[0], localAxes[index].x), Add(Scale(parentAxes[1], localAxes[index].y), Scale(parentAxes[2], localAxes[index].z)));
			return RotationFromAxes(axes);
		}

		Vector3 RelativeRotation(const Vector3& parent, const Vector3& world, const Vector3* preparedParentAxes) {
			Vector3 computedParentAxes[3];
			Vector3 worldAxes[3];
			if (!preparedParentAxes) GetRotationAxes(parent, computedParentAxes);
			const Vector3* parentAxes = preparedParentAxes ? preparedParentAxes : computedParentAxes;
			GetRotationAxes(world, worldAxes);
			Vector3 localAxes[3];
			for (int index = 0; index < 3; ++index) localAxes[index] = {Dot(parentAxes[0], worldAxes[index]), Dot(parentAxes[1], worldAxes[index]), Dot(parentAxes[2], worldAxes[index])};
			return RotationFromAxes(localAxes);
		}

		Vector3 RelativeRotation(const Vector3& parent, const Vector3& world) { return RelativeRotation(parent, world, nullptr); }

		Matrix4 Identity() {
			Matrix4 matrix{};
			matrix.values[0] = 1.0f;
			matrix.values[5] = 1.0f;
			matrix.values[10] = 1.0f;
			matrix.values[15] = 1.0f;
			return matrix;
		}

		Matrix4 Multiply(const Matrix4& left, const Matrix4& right) {
			Matrix4 result{};
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					for (int index = 0; index < 4; ++index) result.values[column * 4 + row] += left.values[index * 4 + row] * right.values[column * 4 + index];
				}
			}
			return result;
		}

		static Matrix4 MultiplyAffine(const Matrix4& left, const Matrix4& right) {
			Matrix4 result{};
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 3; ++row) {
					result.values[column * 4 + row] = left.values[row] * right.values[column * 4] + left.values[4 + row] * right.values[column * 4 + 1] + left.values[8 + row] * right.values[column * 4 + 2];
					if (column == 3) result.values[12 + row] += left.values[12 + row];
				}
			}
			result.values[15] = 1.0f;
			return result;
		}

		Matrix4 Model(const Transform& transform, const Vector3* axes) {
			Matrix4 matrix = Identity();
			const Vector3 effectiveScale = TransformAccess::Scale(transform);
			const float scale[3] = {effectiveScale.x, effectiveScale.y, effectiveScale.z};
			for (int axis = 0; axis < 3; ++axis) {
				matrix.values[axis * 4] = axes[axis].x * scale[axis];
				matrix.values[axis * 4 + 1] = axes[axis].y * scale[axis];
				matrix.values[axis * 4 + 2] = axes[axis].z * scale[axis];
			}
			matrix.values[12] = transform.position.x;
			matrix.values[13] = transform.position.y;
			matrix.values[14] = transform.position.z;
			return matrix;
		}

		Matrix4 Model(const Transform& transform) {
			Vector3 axes[3];
			GetAxes(transform, axes);
			return Model(transform, axes);
		}

		Vector4 Quaternion(const Vector3& rotation) {
			const float x = rotation.x * degreesToRadians * 0.5f, y = rotation.y * degreesToRadians * 0.5f, z = rotation.z * degreesToRadians * 0.5f;
			const float cx = std::cos(x), sx = std::sin(x), cy = std::cos(y), sy = std::sin(y), cz = std::cos(z), sz = std::sin(z);
			return {sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz, cx * cy * cz + sx * sy * sz};
		}

		Vector4 NormalizeQuaternion(Vector4 q) {
			const float length = std::sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
			if (!std::isfinite(length) || length < 0.000001f) return {0.0f, 0.0f, 0.0f, 1.0f};
			return {q.x/length, q.y/length, q.z/length, q.w/length};
		}

		Vector4 InterpolateQuaternion(Vector4 a, Vector4 b, float t) {
			float dot = a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
			if (dot < 0.0f) { b = {-b.x, -b.y, -b.z, -b.w}; dot = -dot; }
			dot = std::clamp(dot, 0.0f, 1.0f);
			float left = 1.0f - t, right = t;
			if (dot < 0.9995f) {
				const float angle = std::acos(dot), denominator = std::sin(angle);
				left = std::sin((1.0f-t)*angle)/denominator; right = std::sin(t*angle)/denominator;
			}
			return NormalizeQuaternion({a.x*left+b.x*right, a.y*left+b.y*right, a.z*left+b.z*right, a.w*left+b.w*right});
		}

		BonePose InterpolatePose(const BonePose& a, const BonePose& b, float t) {
			auto mix = [t](const Vector3& x, const Vector3& y) { return Vector3{x.x+(y.x-x.x)*t, x.y+(y.y-x.y)*t, x.z+(y.z-x.z)*t}; };
			return {mix(a.position, b.position), InterpolateQuaternion(a.rotation, b.rotation, t), mix(a.scale, b.scale)};
		}

		Matrix4 Model(const BonePose& pose) {
			const auto q = NormalizeQuaternion(pose.rotation);
			const float x=q.x, y=q.y, z=q.z, w=q.w;
			Vector3 axes[3] = {{1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)}, {2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)}, {2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)}};
			Transform transform; transform.position = pose.position; transform.scale = pose.scale;
			return Model(transform, axes);
		}

		Matrix4 NormalMatrix(const Transform& transform, const Vector3* axes) {
			Transform normalTransform = transform;
			normalTransform.position = {};
			const auto scale = TransformAccess::Scale(transform);
			TransformAccess::SetScale(normalTransform, {std::abs(scale.x) > 0.0001f ? 1.0f / scale.x : 0.0f, std::abs(scale.y) > 0.0001f ? 1.0f / scale.y : 0.0f, std::abs(scale.z) > 0.0001f ? 1.0f / scale.z : 0.0f});
			return Model(normalTransform, axes);
		}

		Matrix4 NormalMatrix(const Transform& transform) {
			Vector3 axes[3];
			GetAxes(transform, axes);
			return NormalMatrix(transform, axes);
		}

		Vector3 TransformNormal(const Matrix4& normal, const Vector3& value) {
			Vector3 result{
				normal.values[0] * value.x + normal.values[4] * value.y + normal.values[8] * value.z,
				normal.values[1] * value.x + normal.values[5] * value.y + normal.values[9] * value.z,
				normal.values[2] * value.x + normal.values[6] * value.y + normal.values[10] * value.z
			};
			const float length = std::sqrt(result.x * result.x + result.y * result.y + result.z * result.z);
			if (length > 0.0f) {
				result.x /= length;
				result.y /= length;
				result.z /= length;
			}
			return result;
		}

		Bounds EmptyBounds() {
			const float maximum = std::numeric_limits<float>::max();
			return {{maximum, maximum, maximum}, {-maximum, -maximum, -maximum}};
		}

		void Include(Bounds& bounds, const Vector3& point) {
			bounds.minimum.x = std::min(bounds.minimum.x, point.x);
			bounds.minimum.y = std::min(bounds.minimum.y, point.y);
			bounds.minimum.z = std::min(bounds.minimum.z, point.z);
			bounds.maximum.x = std::max(bounds.maximum.x, point.x);
			bounds.maximum.y = std::max(bounds.maximum.y, point.y);
			bounds.maximum.z = std::max(bounds.maximum.z, point.z);
		}

		bool Overlaps(const Bounds& a, const Bounds& b) {
			return a.minimum.x <= b.maximum.x && a.maximum.x >= b.minimum.x && a.minimum.y <= b.maximum.y && a.maximum.y >= b.minimum.y && a.minimum.z <= b.maximum.z && a.maximum.z >= b.minimum.z;
		}

		Vector3 TransformPoint(const Matrix4& model, const Vector3& point) {
			return {
				model.values[0] * point.x + model.values[4] * point.y + model.values[8] * point.z + model.values[12],
				model.values[1] * point.x + model.values[5] * point.y + model.values[9] * point.z + model.values[13],
				model.values[2] * point.x + model.values[6] * point.y + model.values[10] * point.z + model.values[14]
			};
		}

		float Length(const Vector3& value) { return std::sqrt(Dot(value, value)); }

		bool Same(const Vector3& a, const Vector3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

		bool SameTRS(const Transform& a, const Transform& b) { return Same(a.position, b.position) && Same(a.rotation, b.rotation) && Same(TransformAccess::Scale(a), TransformAccess::Scale(b)); }

		Vector3 TransformPoint(const Transform& transform, const Vector3 (&axes)[3], const Vector3& point) {
			const auto scale = TransformAccess::Scale(transform);
			return Add(transform.position, Add(Scale(axes[0], point.x * scale.x), Add(Scale(axes[1], point.y * scale.y), Scale(axes[2], point.z * scale.z))));
		}

		Bounds TransformBounds(const Bounds& bounds, const Matrix4& matrix) {
			const Vector3 center = TransformPoint(matrix, Scale(Add(bounds.minimum, bounds.maximum), 0.5f));
			const Vector3 halfSize = Scale(Subtract(bounds.maximum, bounds.minimum), 0.5f);
			const Vector3 extent{std::abs(matrix.values[0]) * halfSize.x + std::abs(matrix.values[4]) * halfSize.y + std::abs(matrix.values[8]) * halfSize.z, std::abs(matrix.values[1]) * halfSize.x + std::abs(matrix.values[5]) * halfSize.y + std::abs(matrix.values[9]) * halfSize.z, std::abs(matrix.values[2]) * halfSize.x + std::abs(matrix.values[6]) * halfSize.y + std::abs(matrix.values[10]) * halfSize.z};
			return {Subtract(center, extent), Add(center, extent)};
		}

		std::pair<float, float> ProjectBounds(const Bounds& bounds, const Vector3& axis) {
			const Vector3 center = Scale(Add(bounds.minimum, bounds.maximum), 0.5f);
			const Vector3 extent = Scale(Subtract(bounds.maximum, bounds.minimum), 0.5f);
			const float projection = Dot(center, axis);
			const float radius = std::abs(axis.x) * extent.x + std::abs(axis.y) * extent.y + std::abs(axis.z) * extent.z;
			return {projection - radius, projection + radius};
		}

		bool IntersectsSphere(const Bounds& bounds, const Vector3& center, float radius) {
			const Vector3 closest{std::clamp(center.x, bounds.minimum.x, bounds.maximum.x), std::clamp(center.y, bounds.minimum.y, bounds.maximum.y), std::clamp(center.z, bounds.minimum.z, bounds.maximum.z)};
			const Vector3 difference = Subtract(closest, center);
			return Dot(difference, difference) <= radius * radius;
		}
	}

	namespace Math {
		static std::tuple<int, int, int> TriangleCell(const Vector3& a, const Vector3& b, const Vector3& c, int cellSize) {
			if (cellSize <= 0) return {};
			const Vector3 center = Scale(Add(Add(a, b), c), 1.0f / 3.0f);
			return {static_cast<int>(std::floor(center.x / cellSize)), static_cast<int>(std::floor(center.y / cellSize)), static_cast<int>(std::floor(center.z / cellSize))};
		}
	}

	class Component {
		public:
			Object* owner = nullptr;
			virtual ~Component() = default;
	};

	class Camera : public Component {
		public:
			float fieldOfView = 60.0f;
			float near = 0.1f;
			float far = 1000.0f;
			Ray ScreenToRay(const Vector3& position) const;
	};

	class Light : public Component {
		public:
			enum class Type { Directional, Point, Spot };
			bool enabled = true;
			bool renderStatic = false;
			Type type = Type::Directional;
			Vector3 color{1.0f, 1.0f, 1.0f};
			float intensity = 1.0f;
			float fogIntensity = 1.0f;
			float range = 10.0f;
			float radius = 1.0f;
			float innerSpotAngle = 25.0f;
			float outerSpotAngle = 30.0f;
			bool castShadows = true;
			float shadowBias = 0.04f;
			auto LightingKey() const {
				return std::tie(enabled, renderStatic, type, color.x, color.y, color.z, intensity, range, radius, innerSpotAngle, outerSpotAngle, castShadows, shadowBias);
			}
	};

	class ReflectionProbe : public Component {
		public:
			Vector3 size{10.0f, 10.0f, 10.0f};
	};

	struct Bone {
		std::string name;
		std::int32_t parentIndex = -1;
		Transform bindTransform;
		Transform poseTransform;
		BonePose animatedPose;
		bool animated = false;
	};

	namespace Detail { struct SkeletonAccess; }

	class Skeleton : public Component {
		public:
			std::vector<Bone> bones;
			std::uint64_t poseRevision = 1;

			bool Validate() {
				if (!EnsureTopology()) return false;
				for (const auto& bone : bones) if (!Finite(bone.bindTransform) || !Finite(bone.poseTransform)) return false;
				return true;
			}

			void InitializePose() {
				for (auto& bone : bones) { bone.poseTransform = bone.bindTransform; bone.animated = false; }
				bindValid = globalValid = paletteValid = false;
				inverseBindMatrices.clear();
				poseGlobalMatrices.clear();
				poseMatrices.clear();
				++poseRevision;
			}

			int FindBone(const std::string& name) const {
				for (std::size_t i = 0; i < bones.size(); ++i) if (bones[i].name == name) return static_cast<int>(i);
				return -1;
			}
			bool BoneWorldPosition(const std::string& name, Vector3& position);
			bool BoneWorldRotation(const std::string& name, Vector3& rotation);
			void MarkPoseDirty() { ++poseRevision; }
			void SetPoseTransform(std::size_t boneIndex, const Transform& transform) { if (boneIndex >= bones.size()) return; auto& bone = bones[boneIndex]; bone.poseTransform = transform; bone.animated = false; MarkPoseDirty(); }

			const std::vector<Math::Matrix4>& PoseMatrices() {
				PoseGlobalMatrices();
				InverseBindMatrices();
				if (paletteValid && paletteGlobalVersion == globalVersion && paletteBindVersion == bindVersion) return poseMatrices;
				poseMatrices.resize(bones.size());
				for (std::size_t index = 0; index < bones.size(); ++index) poseMatrices[index] = Math::MultiplyAffine(poseGlobalMatrices[index], inverseBindMatrices[index]);
				paletteGlobalVersion = globalVersion;
				paletteBindVersion = bindVersion;
				paletteValid = true;
				return poseMatrices;
			}

			const std::vector<Math::Matrix4>& InverseBindMatrices() {
				EnsureTopology();
				bool changed = !bindValid || bindTopologyVersion != topologyVersion || bindSnapshot.size() != bones.size();
				for (std::size_t index = 0; !changed && index < bones.size(); ++index) changed = !Math::SameTRS(bindSnapshot[index], bones[index].bindTransform);
				if (!changed) return inverseBindMatrices;
				BuildMatrices(true, bindGlobals);
				inverseBindMatrices.resize(bones.size());
				for (std::size_t index = 0; index < bones.size(); ++index) inverseBindMatrices[index] = InverseAffine(bindGlobals[index]);
				bindSnapshot.resize(bones.size());
				for (std::size_t index = 0; index < bones.size(); ++index) bindSnapshot[index] = bones[index].bindTransform;
				bindTopologyVersion = topologyVersion;
				bindValid = true;
				++bindVersion;
				return inverseBindMatrices;
			}

			const std::vector<Math::Matrix4>& PoseGlobalMatrices() {
				EnsureTopology();
				if (globalValid && cachedPoseRevision == poseRevision && globalTopologyVersion == topologyVersion) return poseGlobalMatrices;
				BuildMatrices(false, poseGlobalMatrices);
				cachedPoseRevision = poseRevision;
				globalTopologyVersion = topologyVersion;
				globalValid = true;
				++globalVersion;
				return poseGlobalMatrices;
			}

		private:
			friend class Animator;
			friend struct Detail::SkeletonAccess;
			std::vector<Math::Matrix4> inverseBindMatrices, bindGlobals;
			std::vector<Math::Matrix4> poseGlobalMatrices, poseMatrices;
			std::vector<Transform> bindSnapshot;
			std::vector<std::int32_t> topologySnapshot;
			std::vector<std::size_t> parentFirst, hierarchyPath;
			std::vector<std::uint8_t> hierarchyStates;
			std::uint64_t cachedPoseRevision = 0, topologyVersion = 0, globalTopologyVersion = 0, bindTopologyVersion = 0;
			std::uint64_t globalVersion = 0, bindVersion = 0, paletteGlobalVersion = 0, paletteBindVersion = 0;
			bool topologyValid = false, topologyOk = false, globalValid = false, bindValid = false, paletteValid = false;

			static bool Finite(const Transform& transform) {
				return std::isfinite(transform.position.x) && std::isfinite(transform.position.y) && std::isfinite(transform.position.z) && std::isfinite(transform.rotation.x) && std::isfinite(transform.rotation.y) && std::isfinite(transform.rotation.z) && std::isfinite(transform.scale.x) && std::isfinite(transform.scale.y) && std::isfinite(transform.scale.z);
			}

			bool EnsureTopology() {
				bool changed = !topologyValid || topologySnapshot.size() != bones.size();
				for (std::size_t index = 0; !changed && index < bones.size(); ++index) changed = topologySnapshot[index] != bones[index].parentIndex;
				if (!changed) return topologyOk;
				topologySnapshot.resize(bones.size());
				for (std::size_t index = 0; index < bones.size(); ++index) topologySnapshot[index] = bones[index].parentIndex;
				topologyValid = true;
				++topologyVersion;
				parentFirst.clear();
				topologyOk = bones.size() <= static_cast<std::size_t>(std::numeric_limits<std::uint16_t>::max()) + 1;
				for (std::size_t index = 0; topologyOk && index < bones.size(); ++index) {
					const auto parent = bones[index].parentIndex;
					topologyOk = parent >= -1 && parent < static_cast<std::int32_t>(bones.size()) && parent != static_cast<std::int32_t>(index);
				}
				hierarchyStates.assign(bones.size(), 0);
				for (std::size_t index = 0; topologyOk && index < bones.size(); ++index) {
					if (hierarchyStates[index] == 2) continue;
					hierarchyPath.clear();
					std::int32_t current = static_cast<std::int32_t>(index);
					while (current >= 0 && hierarchyStates[current] == 0) {
						hierarchyStates[current] = 1;
						hierarchyPath.push_back(static_cast<std::size_t>(current));
						current = bones[current].parentIndex;
					}
					topologyOk = current < 0 || hierarchyStates[current] != 1;
					for (auto entry = hierarchyPath.rbegin(); entry != hierarchyPath.rend(); ++entry) {
						hierarchyStates[*entry] = 2;
						parentFirst.push_back(*entry);
					}
				}
				if (!topologyOk) {
					SDL_Log("Skeleton hierarchy is invalid");
					parentFirst.clear();
				}
				return topologyOk;
			}

			void BuildMatrices(bool bindPose, std::vector<Math::Matrix4>& matrices) {
				matrices.assign(bones.size(), Math::Identity());
				for (const auto index : parentFirst) {
					const auto& bone = bones[index];
					const auto local = !bindPose && bone.animated ? Math::Model(bone.animatedPose) : Math::Model(bindPose ? bone.bindTransform : bone.poseTransform);
					matrices[index] = bone.parentIndex < 0 ? local : Math::MultiplyAffine(matrices[bone.parentIndex], local);
				}
			}

			static Math::Matrix4 InverseAffine(const Math::Matrix4& matrix) {
				const float a00 = matrix.values[0], a01 = matrix.values[4], a02 = matrix.values[8];
				const float a10 = matrix.values[1], a11 = matrix.values[5], a12 = matrix.values[9];
				const float a20 = matrix.values[2], a21 = matrix.values[6], a22 = matrix.values[10];
				const float determinant = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
				if (!std::isfinite(determinant) || std::abs(determinant) < 0.000001f) return Math::Identity();
				const float inverseDeterminant = 1.0f / determinant;
				Math::Matrix4 inverse = Math::Identity();
				inverse.values[0] = (a11 * a22 - a12 * a21) * inverseDeterminant;
				inverse.values[4] = (a02 * a21 - a01 * a22) * inverseDeterminant;
				inverse.values[8] = (a01 * a12 - a02 * a11) * inverseDeterminant;
				inverse.values[1] = (a12 * a20 - a10 * a22) * inverseDeterminant;
				inverse.values[5] = (a00 * a22 - a02 * a20) * inverseDeterminant;
				inverse.values[9] = (a02 * a10 - a00 * a12) * inverseDeterminant;
				inverse.values[2] = (a10 * a21 - a11 * a20) * inverseDeterminant;
				inverse.values[6] = (a01 * a20 - a00 * a21) * inverseDeterminant;
				inverse.values[10] = (a00 * a11 - a01 * a10) * inverseDeterminant;
				inverse.values[12] = -(inverse.values[0] * matrix.values[12] + inverse.values[4] * matrix.values[13] + inverse.values[8] * matrix.values[14]);
				inverse.values[13] = -(inverse.values[1] * matrix.values[12] + inverse.values[5] * matrix.values[13] + inverse.values[9] * matrix.values[14]);
				inverse.values[14] = -(inverse.values[2] * matrix.values[12] + inverse.values[6] * matrix.values[13] + inverse.values[10] * matrix.values[14]);
				return inverse;
			}
	};

	struct Detail::SkeletonAccess {
		static std::pair<std::uint64_t, std::uint64_t> PaletteVersions(const Skeleton& skeleton) { return {skeleton.paletteGlobalVersion, skeleton.paletteBindVersion}; }
		static std::uint64_t BindVersion(const Skeleton& skeleton) { return skeleton.bindVersion; }
		static std::uint64_t GlobalVersion(const Skeleton& skeleton) { return skeleton.globalVersion; }
	};

	struct SkinInfluence {
		std::uint16_t boneIndices[4]{};
		std::uint16_t weights[4]{};
	};

	struct MeshVertex {
		Vector3 position;
		Vector3 normal;
		float uv[2];
		float color[4]{1.0f, 1.0f, 1.0f, 1.0f};
		float lightingUV[2]{};
	};

	struct MeshData {
		std::vector<MeshVertex> vertices;
		std::vector<std::uint32_t> indices;
		std::vector<SkinInfluence> skinWeights;

		bool Validate() const {
			bool valid = vertices.size() <= std::numeric_limits<std::uint32_t>::max() / sizeof(MeshVertex) && indices.size() <= std::numeric_limits<std::uint32_t>::max() / sizeof(std::uint32_t) && (skinWeights.empty() || skinWeights.size() == vertices.size());
			for (std::size_t index = 0; valid && index < vertices.size(); ++index) valid = std::isfinite(vertices[index].position.x) && std::isfinite(vertices[index].position.y) && std::isfinite(vertices[index].position.z);
			for (std::size_t index = 0; valid && index < indices.size(); ++index) valid = indices[index] < vertices.size();
			for (std::size_t index = 0; valid && index < skinWeights.size(); ++index) {
				const auto& weights = skinWeights[index].weights;
				valid = static_cast<std::uint32_t>(weights[0]) + weights[1] + weights[2] + weights[3] == std::numeric_limits<std::uint16_t>::max();
			}
			if (!valid) SDL_Log("Mesh data is invalid");
			return valid;
		}
	};

	namespace Detail {
		bool ValidateSkeletonIndices(const MeshData& data, const Skeleton& skeleton) {
			if (data.skinWeights.empty()) return true;
			bool valid = !skeleton.bones.empty();
			for (std::size_t index = 0; valid && index < data.skinWeights.size(); ++index) for (const auto bone : data.skinWeights[index].boneIndices) valid = valid && bone < skeleton.bones.size();
			if (!valid) SDL_Log("Mesh skin weights reference invalid bones");
			return valid;
		}
	}

	namespace Detail {
		MeshData RectangularPlane(int columns, int rows) {
			MeshData mesh;
			const int rowSize = columns + 1;
			mesh.vertices.reserve(static_cast<std::size_t>(rowSize) * (rows + 1));
			mesh.indices.reserve(static_cast<std::size_t>(columns) * rows * 6);
			for (int y = 0; y <= rows; ++y) {
				const float v = static_cast<float>(y) / rows;
				for (int x = 0; x <= columns; ++x) {
					const float u = static_cast<float>(x) / columns;
					mesh.vertices.push_back({{u - 0.5f, v - 0.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {u, v}});
				}
			}
			for (int y = 0; y < rows; ++y) for (int x = 0; x < columns; ++x) {
				const std::uint32_t first = y * rowSize + x, next = first + rowSize;
				mesh.indices.insert(mesh.indices.end(), {first, next + 1, next, first, first + 1, next + 1});
			}
			return mesh;
		}
	}

	struct Primitive {
		enum class Shape { Cube, Capsule, Plane, Polygon };
		Shape shape;
		static const Primitive Cube;
		static const Primitive Capsule;
		static const Primitive Plane;
		static const Primitive Polygon;
		MeshData Mesh(Vector3 size = {1.0f, 1.0f, 1.0f}) const;
		MeshData Mesh(int subdivisions) const;
		static float CapsuleRadius(Vector3 size) {
			return std::min({size.x, size.y, size.z}) * 0.5f;
		}
	};

	inline const Primitive Primitive::Cube{Primitive::Shape::Cube};
	inline const Primitive Primitive::Capsule{Primitive::Shape::Capsule};
	inline const Primitive Primitive::Plane{Primitive::Shape::Plane};
	inline const Primitive Primitive::Polygon{Primitive::Shape::Polygon};

	inline MeshData Primitive::Mesh(int subdivisions) const {
		if (shape == Shape::Polygon) {
			const int points = std::clamp(subdivisions, 3, 1 << 20);
			MeshData mesh;
			mesh.vertices.reserve(static_cast<std::size_t>(points) + 1);
			mesh.indices.reserve(static_cast<std::size_t>(points) * 3);
			mesh.vertices.push_back({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.5f, 0.5f}});
			for (int i = 0; i < points; ++i) {
				const float angle = 6.28318530718f * static_cast<float>(i) / points;
				const float x = 0.5f * std::cos(angle), y = 0.5f * std::sin(angle);
				mesh.vertices.push_back({{x, y, 0.0f}, {0.0f, 0.0f, 1.0f}, {x + 0.5f, y + 0.5f}});
				mesh.indices.insert(mesh.indices.end(), {0u, static_cast<std::uint32_t>(i + 1), static_cast<std::uint32_t>((i + 1) % points + 1)});
			}
			return mesh;
		}
		if (shape != Shape::Plane) return Mesh(Vector3{1.0f, 1.0f, 1.0f});
		subdivisions = std::clamp(subdivisions, 1, 8192);
		return Detail::RectangularPlane(subdivisions, subdivisions);
	}

	inline MeshData Primitive::Mesh(Vector3 size) const {
		if (shape == Shape::Polygon) {
			MeshData mesh = Mesh(32);
			for (auto& vertex : mesh.vertices) { vertex.position.x *= size.x; vertex.position.y *= size.y; }
			return mesh;
		}
		if (shape == Shape::Plane) {
			MeshData mesh = Mesh(1);
			for (auto& vertex : mesh.vertices) {
				vertex.position.x *= size.x;
				vertex.position.y *= size.y;
			}
			return mesh;
		}
		if (shape == Shape::Cube) {
			MeshData mesh;
			mesh.vertices.reserve(24);
			mesh.indices.reserve(36);
			const Vector3 faces[6][4] = {
				{{-0.5f,-0.5f,0.5f}, {0.5f,-0.5f,0.5f}, {0.5f,0.5f,0.5f}, {-0.5f,0.5f,0.5f}},
				{{0.5f,-0.5f,-0.5f}, {-0.5f,-0.5f,-0.5f}, {-0.5f,0.5f,-0.5f}, {0.5f,0.5f,-0.5f}},
				{{0.5f,-0.5f,0.5f}, {0.5f,-0.5f,-0.5f}, {0.5f,0.5f,-0.5f}, {0.5f,0.5f,0.5f}},
				{{-0.5f,-0.5f,-0.5f}, {-0.5f,-0.5f,0.5f}, {-0.5f,0.5f,0.5f}, {-0.5f,0.5f,-0.5f}},
				{{-0.5f,0.5f,0.5f}, {0.5f,0.5f,0.5f}, {0.5f,0.5f,-0.5f}, {-0.5f,0.5f,-0.5f}},
				{{-0.5f,-0.5f,-0.5f}, {0.5f,-0.5f,-0.5f}, {0.5f,-0.5f,0.5f}, {-0.5f,-0.5f,0.5f}}
			};
			const Vector3 normals[6] = {{0,0,1}, {0,0,-1}, {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}};
			for (int face = 0; face < 6; ++face) {
				const std::uint32_t first = static_cast<std::uint32_t>(mesh.vertices.size());
				for (int corner = 0; corner < 4; ++corner) mesh.vertices.push_back({{faces[face][corner].x * size.x, faces[face][corner].y * size.y, faces[face][corner].z * size.z}, normals[face], {corner == 1 || corner == 2 ? 1.0f : 0.0f, corner >= 2 ? 1.0f : 0.0f}});
				mesh.indices.insert(mesh.indices.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
			}
			return mesh;
		}
		MeshData mesh;
		const float radius = CapsuleRadius(size);
		const float halfStraight = std::max(0.0f, size.z * 0.5f - radius);
		constexpr int sides = 16;
		constexpr int hemisphereRings = 8;
		constexpr float pi = 3.14159265358979323846f;
		static const std::array<std::array<float, 2>, sides + 1> azimuths = [] {
			std::array<std::array<float, 2>, sides + 1> values{};
			for (int side = 0; side <= sides; ++side) {
				const float azimuth = static_cast<float>(side) / sides * 2.0f * pi;
				values[side] = {std::cos(azimuth), std::sin(azimuth)};
			}
			return values;
		}();
		const int upperStart = halfStraight > 0.0f ? 0 : 1;
		const std::size_t ringCount = static_cast<std::size_t>(hemisphereRings + 1 + hemisphereRings - upperStart + 1);
		mesh.vertices.reserve(ringCount * (sides + 1));
		mesh.indices.reserve((ringCount - 1) * sides * 6);
		auto addRing = [&](float angle, float centerZ) {
			const float cosineAngle = std::cos(angle);
			const float sineAngle = std::sin(angle);
			const float ringRadius = radius * cosineAngle;
			const float z = centerZ + radius * sineAngle;
			const float v = size.z > 0.0f ? z / size.z + 0.5f : 0.5f;
			for (int side = 0; side <= sides; ++side) {
				const float u = static_cast<float>(side) / sides;
				const float cosine = azimuths[side][0];
				const float sine = azimuths[side][1];
				mesh.vertices.push_back({{ringRadius * cosine, ringRadius * sine, z}, {cosineAngle * cosine, cosineAngle * sine, sineAngle}, {u, v}});
			}
		};
		for (int ring = 0; ring <= hemisphereRings; ++ring) addRing(-pi * 0.5f + static_cast<float>(ring) / hemisphereRings * pi * 0.5f, -halfStraight);
		for (int ring = upperStart; ring <= hemisphereRings; ++ring) addRing(static_cast<float>(ring) / hemisphereRings * pi * 0.5f, halfStraight);
		for (std::uint32_t ring = 0; ring + 1 < ringCount; ++ring) for (int side = 0; side < sides; ++side) {
			const std::uint32_t first = ring * (sides + 1) + side;
			const std::uint32_t next = first + sides + 1;
			mesh.indices.insert(mesh.indices.end(), {first, first + 1, next, first + 1, next + 1, next});
		}
		return mesh;
	}

	class Texture {
		public:
			Texture() = default;
			explicit Texture(std::string_view path);

			int Width() const;
			int Height() const;

		private:
			struct Resource;
			std::shared_ptr<Resource> resource_;

			friend struct TextureAccess;
	};

	struct Texture::Resource {
		std::size_t layers = 1;
		std::string blendSource;
		int width = 0;
		int height = 0;
		std::vector<std::uint8_t> pixels;
	};

	struct TextureAccess {
		using Resource = Texture::Resource;
		static auto& Cache() {
			static std::map<std::string, std::shared_ptr<Resource>> cache;
			return cache;
		}
		static const Resource* Data(const Texture& texture) { return texture.resource_.get(); }
		static std::string Store(std::shared_ptr<Resource> resource, bool angled = false) {
			static std::uint64_t next = 0;
			std::string key = std::string(angled ? "sapphire:aligned:" : "sapphire:blend:") + std::to_string(++next);
			Cache().emplace(key, std::move(resource));
			return key;
		}
	};

	Texture::Texture(std::string_view path) {
		try {
			if (path.empty()) return;
			auto resolved = (ResourceDirectory() / std::string(path)).lexically_normal();
			std::string key = path.substr(0, 9) == "sapphire:" ? std::string(path) : resolved.string();
			auto& cache = TextureAccess::Cache();
			if (auto found = cache.find(key); found != cache.end()) { resource_ = found->second; return; }
			using Surface = std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)>;
			Surface loaded(SDL_LoadSurface(resolved.string().c_str()), SDL_DestroySurface);
			if (!loaded) return;
			Surface rgba(SDL_ConvertSurface(loaded.get(), SDL_PIXELFORMAT_RGBA32), SDL_DestroySurface);
			if (!rgba || rgba->w <= 0 || rgba->h <= 0 || rgba->pitch <= 0) return;
			const auto width = static_cast<std::size_t>(rgba->w);
			if (width > std::numeric_limits<std::size_t>::max() / 4 / rgba->h) return;
			auto resource = std::make_shared<Resource>();
			resource->width = rgba->w;
			resource->height = rgba->h;
			resource->pixels.resize(width * rgba->h * 4);
			for (int y = 0; y < rgba->h; ++y) std::memcpy(resource->pixels.data() + y * width * 4, static_cast<const std::uint8_t*>(rgba->pixels) + static_cast<std::size_t>(y) * rgba->pitch, width * 4);
			cache.emplace(std::move(key), resource);
			resource_ = std::move(resource);
		}
		catch (...) {}
	}

	int Texture::Width() const { return resource_ ? resource_->width : 0; }
	int Texture::Height() const { return resource_ ? resource_->height : 0; }

	struct Material {
		Vector3 baseColor{1.0f, 1.0f, 1.0f};
		Vector3 emissive;
		std::string baseTexturePath;
		std::string normalTexturePath;
		std::string ormTexturePath;
		std::string displacementTexturePath;
		std::string displacementMaskTexturePath;
		std::string opacityTexturePath;
		std::string vertexModifierSource;
		std::string fragmentNormalSource;
		std::string depthSurfaceSource;
		float roughness = 1.0f;
		float metallic = 0.0f;
		float normalScale = 1.0f;
		float aoStrength = 1.0f;
		float displacementScale = 0.05f;
		float uvScale[2]{1.0f, 1.0f};
		float uvOffset[2]{};
		bool flipNormalY = false;
		bool transparent = false;
		bool unlit = false;
		bool excludeFromSceneDepth = false;
		float opacity = 1.0f;
		std::array<float, 16> customData{};

		auto Key() const {
			return std::tie(baseTexturePath, normalTexturePath, ormTexturePath, displacementTexturePath, displacementMaskTexturePath, opacityTexturePath, vertexModifierSource, fragmentNormalSource, depthSurfaceSource, baseColor.x, baseColor.y, baseColor.z, emissive.x, emissive.y, emissive.z, roughness, metallic, normalScale, aoStrength, displacementScale, uvScale[0], uvScale[1], uvOffset[0], uvOffset[1], flipNormalY, transparent, unlit, excludeFromSceneDepth, opacity, customData);
		}

		bool HasShaderModifiers() const { return !vertexModifierSource.empty() || !fragmentNormalSource.empty() || !depthSurfaceSource.empty(); }
		bool operator<(const Material& other) const { return Key() < other.Key(); }

	};

	namespace Detail {
		float BlendUnit(float value) { return std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f; }
		float BlendLinear(float value) { return value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f); }
		float BlendSRGB(float value) { return value <= 0.0031308f ? value * 12.92f : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f; }

		std::array<float, 4> SampleBlendTexture(const Texture& texture, double u, double v, std::array<float, 4> fallback, bool srgb = false) {
			const auto* image = TextureAccess::Data(texture);
			if (!image || !std::isfinite(u) || !std::isfinite(v)) return fallback;
			const double x = (u - std::floor(u)) * image->width - 0.5;
			const double y = (v - std::floor(v)) * image->height - 0.5;
			const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
			const float fx = static_cast<float>(x - x0), fy = static_cast<float>(y - y0);
			std::array<float, 4> result{};
			for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
				const int px = (x0 + dx + image->width) % image->width;
				const int py = (y0 + dy + image->height) % image->height;
				const auto offset = (static_cast<std::size_t>(py) * image->width + px) * 4;
				const float weight = (dx ? fx : 1.0f - fx) * (dy ? fy : 1.0f - fy);
				for (int channel = 0; channel < 4; ++channel) {
					float value = image->pixels[offset + channel] / 255.0f;
					if (srgb && channel < 3) value = BlendLinear(value);
					result[channel] += value * weight;
				}
			}
			return result;
		}

		std::string OpacityTexture(const Material& material) {
			if (material.opacityTexturePath.empty() || material.baseTexturePath.substr(0, 17) == "sapphire:aligned:") return material.baseTexturePath;
			try {
				static std::map<std::pair<std::string, std::string>, std::string> cache;
				std::pair<std::string, std::string> key{material.baseTexturePath, material.opacityTexturePath};
				if (auto found = cache.find(key); found != cache.end()) return found->second;
				Texture base(material.baseTexturePath), opacity(material.opacityTexturePath);
				const auto* baseData = TextureAccess::Data(base);
				const auto* opacityData = TextureAccess::Data(opacity);
				if (!opacityData || opacityData->layers != 1 || (baseData && baseData->layers != 1)) return material.baseTexturePath;
				auto image = std::make_shared<TextureAccess::Resource>();
				image->width = std::max(baseData ? baseData->width : 1, opacityData->width);
				image->height = std::max(baseData ? baseData->height : 1, opacityData->height);
				if (image->width <= 0 || image->height <= 0 || static_cast<std::size_t>(image->width) > std::numeric_limits<std::size_t>::max() / 4 / image->height) return material.baseTexturePath;
				image->pixels.resize(static_cast<std::size_t>(image->width) * image->height * 4);
				auto fetch = [&](const TextureAccess::Resource* data, const Texture& texture, int x, int y, int channel, float fallback) -> std::uint8_t {
					if (!data) return static_cast<std::uint8_t>(fallback * 255.0f);
					if (data->width == image->width && data->height == image->height) return data->pixels[(static_cast<std::size_t>(y) * image->width + x) * 4 + channel];
					const auto value = SampleBlendTexture(texture, (x + 0.5) / image->width, (y + 0.5) / image->height, {fallback, fallback, fallback, fallback})[channel];
					return static_cast<std::uint8_t>(std::round(BlendUnit(value) * 255.0f));
				};
				for (int y = 0; y < image->height; ++y) for (int x = 0; x < image->width; ++x) {
					const auto offset = (static_cast<std::size_t>(y) * image->width + x) * 4;
					for (int c = 0; c < 3; ++c) image->pixels[offset + c] = fetch(baseData, base, x, y, c, 1.0f);
					image->pixels[offset + 3] = static_cast<std::uint8_t>((fetch(baseData, base, x, y, 3, 1.0f) * fetch(opacityData, opacity, x, y, 0, 1.0f) + 127) / 255);
				}
				auto path = TextureAccess::Store(std::move(image));
				cache.emplace(std::move(key), path);
				return path;
			}
			catch (...) { return material.baseTexturePath; }
		}

	}

	template <typename Amount, std::enable_if_t<std::is_arithmetic_v<std::decay_t<Amount>> || std::is_same_v<std::decay_t<Amount>, Texture>, int> = 0>
	Material Blend(const Material& a, const Material& b, const Amount& blendAmount) {
		Texture mask;
		float amount = 0.0f;
		if constexpr (std::is_same_v<std::decay_t<Amount>, Texture>) mask = blendAmount;
		else amount = static_cast<float>(blendAmount);
		try {
			using Key = std::tuple<Material, Material, float, const TextureAccess::Resource*>;
			static std::map<Key, Material> cache;
			amount = Detail::BlendUnit(amount);
			const auto* maskData = TextureAccess::Data(mask);
			if (!maskData && amount == 0.0f) return a;
			if (!maskData && amount == 1.0f) return b;
			Key key{a, b, amount, maskData};
			if (auto found = cache.find(key); found != cache.end()) return found->second;
			constexpr std::array<std::string Material::*, 5> paths{&Material::baseTexturePath, &Material::normalTexturePath, &Material::ormTexturePath, &Material::displacementTexturePath, &Material::displacementMaskTexturePath};
			std::array<Texture, 5> first, second;
			for (std::size_t i = 0; i < paths.size(); ++i) { first[i] = Texture(i ? a.*paths[i] : Detail::OpacityTexture(a)); second[i] = Texture(i ? b.*paths[i] : Detail::OpacityTexture(b)); }
			Material result = a;
			result.opacityTexturePath.clear();
			result.baseColor = {1.0f, 1.0f, 1.0f};
			result.roughness = 1.0f;
			result.metallic = 1.0f;
			result.normalScale = 1.0f;
			result.aoStrength = 1.0f;
			result.opacity = 1.0f;
			result.flipNormalY = false;
			result.transparent = a.transparent || b.transparent;
			result.uvScale[0] = result.uvScale[1] = 1.0f;
			result.uvOffset[0] = result.uvOffset[1] = 0.0f;
			result.displacementScale = std::max(std::abs(a.displacementScale), std::abs(b.displacementScale));
			result.displacementMaskTexturePath.clear();
			for (std::size_t channel = 0; channel < 4; ++channel) {
				if (channel != 0 && channel != 2 && !first[channel].Width() && !second[channel].Width()) { (result.*paths[channel]).clear(); continue; }
				auto image = std::make_shared<TextureAccess::Resource>();
				image->width = std::max({1, first[channel].Width(), second[channel].Width(), mask.Width()});
				image->height = std::max({1, first[channel].Height(), second[channel].Height(), mask.Height()});
				if (channel == 3) {
					image->width = std::max({image->width, first[4].Width(), second[4].Width()});
					image->height = std::max({image->height, first[4].Height(), second[4].Height()});
				}
				if (static_cast<std::size_t>(image->width) > std::numeric_limits<std::size_t>::max() / 4 / image->height) return a;
				image->pixels.resize(static_cast<std::size_t>(image->width) * image->height * 4);
				for (int y = 0; y < image->height; ++y) for (int x = 0; x < image->width; ++x) {
					const double u = (x + 0.5) / image->width, v = (y + 0.5) / image->height;
					const float weight = maskData ? Detail::SampleBlendTexture(mask, u, v, {})[0] : amount;
					std::array<std::array<float, 4>, 2> samples;
					for (int side = 0; side < 2; ++side) {
						const auto& material = side ? b : a;
						const auto& textures = side ? second : first;
						const double su = u * material.uvScale[0] + material.uvOffset[0], sv = v * material.uvScale[1] + material.uvOffset[1];
						const std::array<float, 4> fallback = channel == 1 ? std::array<float, 4>{0.5f, 0.5f, 1.0f, 1.0f} : channel == 3 ? std::array<float, 4>{0.5f, 0.5f, 0.5f, 1.0f} : std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f};
						auto value = Detail::SampleBlendTexture(textures[channel], su, sv, fallback, channel == 0);
						if (channel == 0) {
							value[0] *= material.baseColor.x; value[1] *= material.baseColor.y; value[2] *= material.baseColor.z;
							value[3] *= Detail::BlendUnit(material.opacity);
						}
						else if (channel == 1) {
							value[0] = (value[0] * 2.0f - 1.0f) * std::max(0.0f, material.normalScale);
							value[1] = (value[1] * 2.0f - 1.0f) * std::max(0.0f, material.normalScale) * (material.flipNormalY ? -1.0f : 1.0f);
							value[2] = value[2] * 2.0f - 1.0f;
							const float length = std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
							if (length > 0.0f) for (int c = 0; c < 3; ++c) value[c] /= length;
						}
						else if (channel == 2) {
							value[0] = 1.0f + (value[0] - 1.0f) * Detail::BlendUnit(material.aoStrength);
							value[1] *= Detail::BlendUnit(material.roughness);
							value[2] *= Detail::BlendUnit(material.metallic);
						}
						else if (channel == 3) value[0] = result.displacementScale > 0.0f ? 0.5f + (value[0] - 0.5f) * material.displacementScale * Detail::SampleBlendTexture(textures[4], su, sv, {1.0f, 1.0f, 1.0f, 1.0f})[0] / result.displacementScale : 0.5f;
						samples[side] = value;
					}
					std::array<float, 4> value;
					for (int c = 0; c < 4; ++c) value[c] = samples[0][c] + (samples[1][c] - samples[0][c]) * weight;
					if (channel == 1) {
						const float length = std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
						if (length > 0.000001f) for (int c = 0; c < 3; ++c) value[c] /= length;
						else value = {0.0f, 0.0f, 1.0f, 1.0f};
						for (int c = 0; c < 3; ++c) value[c] = value[c] * 0.5f + 0.5f;
					}
					const auto offset = (static_cast<std::size_t>(y) * image->width + x) * 4;
					for (int c = 0; c < 4; ++c) {
						if (channel == 0 && c < 3) value[c] = Detail::BlendSRGB(value[c]);
						image->pixels[offset + c] = static_cast<std::uint8_t>(std::round(Detail::BlendUnit(value[c]) * 255.0f));
					}
				}
				result.*paths[channel] = TextureAccess::Store(std::move(image));
			}
			cache.emplace(std::move(key), result);
			return result;
		}
		catch (...) { return a; }
	}

	Material BlendAngled(const Material& a, const Material& b, Vector3 direction, float startAngle, float endAngle, float amount) {
		amount = Detail::BlendUnit(amount);
		if (amount == 0.0f) return a;
		if (!std::isfinite(direction.x) || !std::isfinite(direction.y) || !std::isfinite(direction.z) || !std::isfinite(startAngle) || !std::isfinite(endAngle)) return a;
		const double length = std::hypot(static_cast<double>(direction.x), static_cast<double>(direction.y), static_cast<double>(direction.z));
		if (length == 0.0 || startAngle < 0.0f || endAngle > 180.0f || startAngle > endAngle) return a;
		direction = {static_cast<float>(direction.x / length), static_cast<float>(direction.y / length), static_cast<float>(direction.z / length)};
		try {
			struct Node {
				bool leaf = true;
				std::size_t first = 0, second = 0, layer = 0;
				Vector3 direction;
				float start = 0.0f, end = 0.0f, amount = 1.0f;
			};
			struct Graph {
				std::vector<Material> leaves;
				std::vector<Node> nodes;
			};
			using Key = std::tuple<Material, Material, float, float, float, float, float, float>;
			static std::map<Key, Material> cache;
			static std::map<std::string, Graph> graphs;
			Key key{a, b, direction.x, direction.y, direction.z, startAngle, endAngle, amount};
			if (auto found = cache.find(key); found != cache.end()) return found->second;
			Graph graph;
			std::map<Material, std::size_t> leafIndices;
			auto addLeaf = [&](const Material& material) {
				auto [entry, inserted] = leafIndices.emplace(material, graph.leaves.size());
				if (inserted) graph.leaves.push_back(material);
				return entry->second;
			};
			auto append = [&](const Material& material) {
				if (auto found = graphs.find(material.baseTexturePath); found != graphs.end()) {
					const auto offset = graph.nodes.size();
					std::vector<std::size_t> layers;
					for (const auto& leaf : found->second.leaves) layers.push_back(addLeaf(leaf));
					for (auto node : found->second.nodes) {
						if (node.leaf) node.layer = layers[node.layer];
						else { node.first += offset; node.second += offset; }
						graph.nodes.push_back(node);
					}
				}
				else { Node node; node.layer = addLeaf(material); graph.nodes.push_back(node); }
				return graph.nodes.size() - 1;
			};
			Node root;
			root.leaf = false;
			root.first = append(a);
			root.second = append(b);
			root.direction = direction;
			root.amount = amount;
			root.start = std::cos(startAngle * Math::degreesToRadians);
			root.end = std::cos(endAngle * Math::degreesToRadians);
			graph.nodes.push_back(root);
			auto number = [](float value) { std::ostringstream text; text.imbue(std::locale::classic()); text << std::scientific << std::setprecision(std::numeric_limits<float>::max_digits10) << value; return text.str(); };
			std::string shader = "float4 SampleMaterial(MaterialTexture image, MaterialSampler imageSampler, float2 uv, float3 worldNormal, float2 dx, float2 dy, bool normalMap) {\n";
			for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
				const auto& node = graph.nodes[i];
				const auto name = "v" + std::to_string(i);
				if (node.leaf) shader += "float4 " + name + " = MATERIAL_SAMPLE(image, imageSampler, uv, " + std::to_string(node.layer) + ", dx, dy);\n";
				else {
					const auto& d = node.direction;
					const std::string alignment = "dot(worldNormal,float3(" + number(d.x) + "," + number(d.y) + "," + number(d.z) + "))";
					const std::string angleWeight = node.start == node.end ? "step(" + number(node.start) + "," + alignment + ")" : "smoothstep(" + number(node.end) + "," + number(node.start) + "," + alignment + ")";
					const std::string weight = "(" + angleWeight + ") * " + number(node.amount);
					shader += "float4 " + name + " = MATERIAL_MIX(v" + std::to_string(node.first) + ",v" + std::to_string(node.second) + "," + weight + ");\n";
					shader += "if(normalMap) { float3 n = " + name + ".xyz * 2.0 - 1.0; float n2 = dot(n,n); " + name + ".xyz = (n2 > 1e-12 ? n * rsqrt(max(n2,1e-12)) : float3(0.0,0.0,1.0)) * 0.5 + 0.5; }\n";
				}
			}
			shader += "return v" + std::to_string(graph.nodes.size() - 1) + ";\n}\n";
			constexpr std::array<std::string Material::*, 5> paths{&Material::baseTexturePath, &Material::normalTexturePath, &Material::ormTexturePath, &Material::displacementTexturePath, &Material::displacementMaskTexturePath};
			std::vector<Material> baked;
			float displacementScale = 0.0f;
			for (const auto& leaf : graph.leaves) { baked.push_back(Blend(leaf, leaf, 0.5f)); displacementScale = std::max(displacementScale, std::abs(baked.back().displacementScale)); }
			Material result = a;
			result.baseColor = {1.0f, 1.0f, 1.0f};
			result.roughness = result.metallic = result.normalScale = result.aoStrength = result.opacity = 1.0f;
			result.flipNormalY = false;
			result.transparent = a.transparent || b.transparent;
			result.uvScale[0] = result.uvScale[1] = 1.0f;
			result.uvOffset[0] = result.uvOffset[1] = 0.0f;
			result.displacementScale = displacementScale;
			for (std::size_t channel = 0; channel < paths.size(); ++channel) {
				std::vector<Texture> sources;
				auto image = std::make_shared<TextureAccess::Resource>();
				image->width = image->height = 1;
				image->layers = baked.size();
				image->blendSource = shader;
				for (const auto& leaf : baked) sources.emplace_back(leaf.*paths[channel]);
				for (const auto& source : sources) { image->width = std::max(image->width, source.Width()); image->height = std::max(image->height, source.Height()); }
				if (static_cast<std::size_t>(image->width) > std::numeric_limits<std::size_t>::max() / 4 / image->height / image->layers) return a;
				const auto layerBytes = static_cast<std::size_t>(image->width) * image->height * 4;
				image->pixels.resize(layerBytes * image->layers);
				for (std::size_t layer = 0; layer < image->layers; ++layer) {
					for (int y = 0; y < image->height; ++y) for (int x = 0; x < image->width; ++x) {
						const double u = (x + 0.5) / image->width, v = (y + 0.5) / image->height;
						const std::array<float, 4> fallback = channel == 1 ? std::array<float, 4>{0.5f, 0.5f, 1.0f, 1.0f} : channel == 3 ? std::array<float, 4>{0.5f, 0.5f, 0.5f, 1.0f} : std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f};
						auto value = Detail::SampleBlendTexture(sources[layer], u, v, fallback, channel == 0);
						if (channel == 3) value[0] = displacementScale > 0.0f ? 0.5f + (value[0] - 0.5f) * baked[layer].displacementScale / displacementScale : 0.5f;
						const auto offset = layer * layerBytes + (static_cast<std::size_t>(y) * image->width + x) * 4;
						for (int c = 0; c < 4; ++c) {
							if (channel == 0 && c < 3) value[c] = Detail::BlendSRGB(value[c]);
							image->pixels[offset + c] = static_cast<std::uint8_t>(std::round(Detail::BlendUnit(value[c]) * 255.0f));
						}
					}
				}
				result.*paths[channel] = TextureAccess::Store(std::move(image), true);
			}
			graphs.emplace(result.baseTexturePath, std::move(graph));
			cache.emplace(std::move(key), result);
			return result;
		}
		catch (...) { return a; }
	}

	struct MeshSection {
		std::uint32_t firstIndex = 0;
		std::uint32_t indexCount = 0;
		std::uint32_t materialIndex = 0;
	};

	struct MeshInstance {
		Vector3 position;
		Vector3 rotation;
		Vector3 scale{1.0f, 1.0f, 1.0f};
		float customData[4]{};
	};

	struct BakedLighting;

	class Mesh : public Component {
		public:
			MeshData data;
			std::shared_ptr<const BakedLighting> bakedLighting;
			std::vector<MeshInstance> instances;
			bool instanced = false;
			Material material;
			std::vector<Material> materials;
			std::vector<MeshSection> sections;
			bool cullBackfaces = true;
			bool castShadows = true;
			Vector3 vertexBoundsPadding{};
			bool vertexAnimated = false;
			std::uint64_t revision = 0;
			std::uint64_t instanceRevision = 0;
			bool IsSkinned() const { return !data.skinWeights.empty(); }
			std::size_t MaterialCount() const { return materials.empty() ? 1 : materials.size(); }
			const Material& GetMaterial(std::size_t index) const { return materials.empty() ? material : materials.at(index); }
			std::size_t SectionCount() const { return sections.empty() ? (data.indices.empty() ? 0 : 1) : sections.size(); }
			MeshSection GetSection(std::size_t index) const { return sections.empty() ? MeshSection{0, static_cast<std::uint32_t>(data.indices.size()), 0} : sections.at(index); }
			std::uint32_t MaterialIndexAt(std::size_t index) const {
				if (sections.empty()) return 0;
				auto section = std::upper_bound(sections.begin(), sections.end(), index, [](std::size_t position, const MeshSection& value) { return position < value.firstIndex; });
				return section == sections.begin() ? 0 : (section - 1)->materialIndex;
			}
			static bool ValidateSections(std::size_t indexCount, std::size_t suppliedMaterialCount, const std::vector<MeshSection>& sectionList) {
				bool valid = suppliedMaterialCount <= std::numeric_limits<std::uint32_t>::max() && (suppliedMaterialCount <= 1 || !sectionList.empty());
				std::size_t nextIndex = 0;
				for (std::size_t index = 0; valid && index < sectionList.size(); ++index) {
					const auto& section = sectionList[index];
					valid = section.firstIndex == nextIndex && section.indexCount && section.indexCount % 3 == 0 && static_cast<std::size_t>(section.firstIndex) + section.indexCount <= indexCount && section.materialIndex < (suppliedMaterialCount ? suppliedMaterialCount : 1);
					nextIndex += section.indexCount;
				}
				valid = valid && (sectionList.empty() || nextIndex == indexCount);
				if (!valid) SDL_Log("Mesh sections are invalid");
				return valid;
			}
			bool Validate() const { return data.Validate() && ValidateSections(data.indices.size(), materials.size(), sections) && !(IsSkinned() && instanced); }
			void MarkDirty() { ++revision; }
			void MarkInstancesDirty() { ++instanceRevision; }
	};

	struct MeshRevision {
		std::uint64_t revision = 0;
		const MeshVertex* vertices = nullptr;
		const std::uint32_t* indices = nullptr;
		const SkinInfluence* skinWeights = nullptr;
		std::size_t vertexCount = 0;
		std::size_t indexCount = 0;
		std::size_t skinWeightCount = 0;
		bool Matches(const Mesh& mesh) const { return revision == mesh.revision && vertices == mesh.data.vertices.data() && indices == mesh.data.indices.data() && skinWeights == mesh.data.skinWeights.data() && vertexCount == mesh.data.vertices.size() && indexCount == mesh.data.indices.size() && skinWeightCount == mesh.data.skinWeights.size(); }
		void Set(const Mesh& mesh) { revision = mesh.revision; vertices = mesh.data.vertices.data(); indices = mesh.data.indices.data(); skinWeights = mesh.data.skinWeights.data(); vertexCount = mesh.data.vertices.size(); indexCount = mesh.data.indices.size(); skinWeightCount = mesh.data.skinWeights.size(); }
	};

	struct LightingPage {
		int resolution = 0;
		std::vector<std::uint32_t> irradiance;
		std::vector<std::uint32_t> shadowMask;
	};

	struct ReflectionCapture {
		Vector3 center;
		Vector3 extent;
		int resolution = 0;
		int levels = 0;
		float brightness = 0.0f;
		std::array<float, 12> irradiance{};
		std::vector<std::uint32_t> texels;
	};

	struct BakedLighting {
		std::shared_ptr<const LightingPage> page;
		MeshData sourceData;
		std::uint64_t attachedRevision = 0;
		std::vector<std::array<float, 2>> triangleUVs;
	};

	class Object {
		public:
			std::string name;
			Object* parent = nullptr;
			Scene* scene = nullptr;
			Transform transform;
			bool renderStatic = true;
			int mapResolution = 0;
			std::shared_ptr<const BakedLighting> bakedLighting;
			bool initializedForApp = true;
			bool deleteRequested = false;
			std::uint64_t transformGeneration = 0;
			explicit Object(std::string name) : name(std::move(name)) {}
			Object(const Object&) = delete;
			Object& operator=(const Object&) = delete;
			Object(Object&&) = delete;
			Object& operator=(Object&&) = delete;
			virtual void Initialize() {}
			virtual void Update() {}
			virtual void OnAnimatorIK() {}
			virtual void LateUpdate() {}
			void PrepareIK();
			void SolveIK();
			virtual void FixedUpdate() {}
			virtual void GUI() {}
			virtual ~Object() = default;
			void Delete() {
				if (deleteRequested) return;
				deleteRequested = true;
				for (auto* child : children) child->Delete();
			}
			bool LoadS3D(const std::string& fileName);

			bool SetBakedLighting(std::shared_ptr<BakedLighting> lighting) {
				try {
					auto* mesh = GetComponent<Mesh>();
					if (!mesh) return false;
					const bool attached = bakedLighting && mesh->revision == bakedLighting->attachedRevision;
					if (!lighting) {
						if (attached) {
							MeshData restored = bakedLighting->sourceData;
							mesh->data = std::move(restored);
							mesh->MarkDirty();
						}
						mesh->bakedLighting.reset();
						bakedLighting.reset();
						return true;
					}
					const auto& source = attached ? bakedLighting->sourceData : mesh->data;
					if (source.indices.size() != lighting->triangleUVs.size() || source.indices.size() > UINT32_MAX || !source.skinWeights.empty()) return false;
					MeshData expanded;
					expanded.vertices.reserve(source.vertices.size());
					expanded.indices.reserve(source.indices.size());
					std::vector<std::vector<std::pair<std::uint64_t, std::uint32_t>>> variants(source.vertices.size());
					for (std::size_t index = 0; index < source.indices.size(); ++index) {
						const auto sourceIndex = source.indices[index];
						if (sourceIndex >= source.vertices.size()) return false;
						std::uint32_t u = 0, v = 0;
						std::memcpy(&u, &lighting->triangleUVs[index][0], sizeof(u));
						std::memcpy(&v, &lighting->triangleUVs[index][1], sizeof(v));
						const std::uint64_t key = (static_cast<std::uint64_t>(u) << 32) | v;
						auto& candidates = variants[sourceIndex];
						auto found = std::find_if(candidates.begin(), candidates.end(), [&](const auto& entry) { return entry.first == key; });
						if (found == candidates.end()) {
							if (expanded.vertices.size() >= UINT32_MAX) return false;
							auto vertex = source.vertices[sourceIndex];
							vertex.lightingUV[0] = lighting->triangleUVs[index][0];
							vertex.lightingUV[1] = lighting->triangleUVs[index][1];
							candidates.emplace_back(key, static_cast<std::uint32_t>(expanded.vertices.size()));
							expanded.vertices.push_back(vertex);
							found = candidates.end() - 1;
						}
						expanded.indices.push_back(found->second);
					}
					MeshData original = source;
					mesh->data = std::move(expanded);
					mesh->MarkDirty();
					lighting->sourceData = std::move(original);
					lighting->attachedRevision = mesh->revision;
					mesh->bakedLighting = lighting;
					bakedLighting = std::move(lighting);
					return true;
				}
				catch (...) { return false; }
			}

			void UpdateWorldTransform() {
				if (parent) parent->UpdateWorldTransform();
				ApplyWorldTransform();
			}

			void UpdateWorldTransformSubtree() {
				UpdateWorldTransform();
				UpdateDescendantWorldTransforms();
			}

			bool HasChildren() const { return !children.empty(); }

			void ApplyWorldTransform() {
				if (!parent) {
					transform.localPosition = transform.position;
					transform.localRotation = transform.rotation;
					transform.localScale = transform.scale;
					return;
				}
				const auto& axes = parent->RotationAxes();
				transform.position = Math::Add(parent->transform.position, Math::Add(Math::Scale(axes[0], transform.localPosition.x * parent->transform.scale.x), Math::Add(Math::Scale(axes[1], transform.localPosition.y * parent->transform.scale.y), Math::Scale(axes[2], transform.localPosition.z * parent->transform.scale.z))));
				if (!composedRotationValid || !Math::Same(composedParentRotation, parent->transform.rotation) || !Math::Same(composedLocalRotation, transform.localRotation)) {
					composedRotation = Math::ComposeRotation(parent->transform.rotation, transform.localRotation, axes);
					composedParentRotation = parent->transform.rotation;
					composedLocalRotation = transform.localRotation;
					composedRotationValid = true;
				}
				transform.rotation = composedRotation;
				transform.scale = {parent->transform.scale.x * transform.localScale.x, parent->transform.scale.y * transform.localScale.y, parent->transform.scale.z * transform.localScale.z};
			}

			void UpdateDescendantWorldTransforms() {
				for (Object* child : children) {
					child->ApplyWorldTransform();
					child->UpdateDescendantWorldTransforms();
				}
			}

			void UpdateWorldTransform(std::uint64_t generation) {
				if (transformGeneration == generation) return;
				if (parent) parent->UpdateWorldTransform(generation);
				ApplyWorldTransform();
				transformGeneration = generation;
			}

			void SetWorldPosition(const Vector3& position) {
				transform.position = position;
				if (!parent) {
					UpdateDescendantWorldTransforms();
					return;
				}
				parent->UpdateWorldTransform();
				const auto& axes = parent->RotationAxes();
				transform.localPosition = LocalPosition(position, parent->transform, axes);
				UpdateDescendantWorldTransforms();
			}

			void SetWorldRotation(const Vector3& rotation) {
				transform.rotation = rotation;
				if (parent) {
					parent->UpdateWorldTransform();
					transform.localRotation = Math::RelativeRotation(parent->transform.rotation, rotation, parent->RotationAxes());
				}
				else transform.localRotation = rotation;
				UpdateDescendantWorldTransforms();
			}

			void SetWorldScale(const Vector3& scale) {
				transform.scale = scale;
				if (parent) parent->UpdateWorldTransform();
				transform.localScale = parent ? RelativeScale(scale, parent->transform.scale) : scale;
				UpdateDescendantWorldTransforms();
			}

			void SetParent(Object* nextParent, bool worldPositionStays = true) {
				if (parent == nextParent) return;
				for (Object* ancestor = nextParent; ancestor; ancestor = ancestor->parent) if (ancestor == this) { SDL_Log("Object cannot be parented to itself or a descendant"); return; }
				const Vector3 worldPosition = transform.position;
				const Vector3 worldRotation = transform.rotation;
				const Vector3 worldScale = transform.scale;
				if (nextParent) nextParent->children.push_back(this);
				if (parent) {
					auto& siblings = parent->children;
					siblings.erase(std::remove(siblings.begin(), siblings.end(), this), siblings.end());
				}
				parent = nextParent;
				if (worldPositionStays) {
					transform.position = worldPosition;
					transform.rotation = worldRotation;
					transform.scale = worldScale;
					if (parent) {
						parent->UpdateWorldTransform();
						const auto& axes = parent->RotationAxes();
						transform.localPosition = LocalPosition(worldPosition, parent->transform, axes);
						transform.localRotation = Math::RelativeRotation(parent->transform.rotation, worldRotation, axes);
						transform.localScale = RelativeScale(worldScale, parent->transform.scale);
					}
					else {
						transform.localPosition = worldPosition;
						transform.localRotation = worldRotation;
						transform.localScale = worldScale;
					}
					UpdateDescendantWorldTransforms();
				}
				else {
					if (!parent) {
						transform.position = transform.localPosition;
						transform.rotation = transform.localRotation;
						transform.scale = transform.localScale;
					}
					UpdateWorldTransform();
					UpdateDescendantWorldTransforms();
				}
			}

			template <typename T>
			T& AddComponent() {
				components.push_back(std::make_unique<T>());
				componentCache.clear();
				components.back()->owner = this;
				return static_cast<T&>(*components.back());
			}

			template <typename T>
			T* GetComponent() {
				static const char type = 0;
				for (const auto& entry : componentCache) if (entry.first == &type) return static_cast<T*>(entry.second);
				for (auto& component : components) {
					if (auto* match = dynamic_cast<T*>(component.get())) {
						componentCache.emplace_back(&type, match);
						return match;
					}
				}
				componentCache.emplace_back(&type, nullptr);
				return nullptr;
			}

			template <typename T>
			T& GetProperty(const std::string& key) {
				return std::any_cast<T&>(properties.at(key));
			}

			template <typename T>
			void SetProperty(const std::string& key, const T& value) {
				properties[key] = value;
			}

		private:
			bool rotationAxesValid = false, composedRotationValid = false;
			Vector3 axesRotation, cachedRotationAxes[3];
			Vector3 composedParentRotation, composedLocalRotation, composedRotation;
			const Vector3 (&RotationAxes())[3] {
				if (!rotationAxesValid || !Math::Same(axesRotation, transform.rotation)) {
					Math::GetRotationAxes(transform.rotation, cachedRotationAxes);
					axesRotation = transform.rotation;
					rotationAxesValid = true;
				}
				return cachedRotationAxes;
			}

			static Vector3 LocalPosition(const Vector3& position, const Transform& parentTransform, const Vector3 (&axes)[3]) {
				const Vector3 offset = Math::Subtract(position, parentTransform.position);
				return {std::abs(parentTransform.scale.x) > 0.0001f ? Math::Dot(offset, axes[0]) / parentTransform.scale.x : 0.0f, std::abs(parentTransform.scale.y) > 0.0001f ? Math::Dot(offset, axes[1]) / parentTransform.scale.y : 0.0f, std::abs(parentTransform.scale.z) > 0.0001f ? Math::Dot(offset, axes[2]) / parentTransform.scale.z : 0.0f};
			}

			static Vector3 RelativeScale(const Vector3& scale, const Vector3& parentScale) {
				return {std::abs(parentScale.x) > 0.0001f ? scale.x / parentScale.x : 0.0f, std::abs(parentScale.y) > 0.0001f ? scale.y / parentScale.y : 0.0f, std::abs(parentScale.z) > 0.0001f ? scale.z / parentScale.z : 0.0f};
			}

			std::vector<BonePose> ikBasePoses;
			std::vector<bool> ikBaseAnimated;
			std::uint64_t ikPoseRevision = 0;
			std::vector<std::unique_ptr<Component>> components;
			std::vector<std::pair<const void*, Component*>> componentCache;
			std::unordered_map<std::string, std::any> properties;
			std::vector<Object*> children;
	};

	Ray Camera::ScreenToRay(const Vector3& position) const {
		if (!owner) return {{}, {0.0f, 1.0f, 0.0f}};
		Vector3 axes[3];
		Math::GetAxes(owner->transform, axes);
		const Vector3 forward = Math::Scale(axes[1], -1.0f), right = Math::Scale(axes[0], -1.0f), up = axes[2];
		if (Screen::width <= 0 || Screen::height <= 0 || !std::isfinite(position.x) || !std::isfinite(position.y)) return {owner->transform.position, forward};
		const float tangent = std::tan(fieldOfView * Math::degreesToRadians * 0.5f);
		const float x = (position.x / Screen::width * 2.0f - 1.0f) * tangent * Screen::width / Screen::height;
		const float y = (1.0f - position.y / Screen::height * 2.0f) * tangent;
		const Vector3 direction = Math::Normalize(Math::Add(forward, Math::Add(Math::Scale(right, x), Math::Scale(up, y))));
		const float facing = Math::Dot(direction, forward);
		return {Math::Add(owner->transform.position, Math::Scale(direction, facing > 0.0f ? near / facing : 0.0f)), direction};
	}

	struct AnimationClip {
		std::uint32_t boneCount = 0;
		std::uint32_t frameCount = 0;
		float sampleRate = 0.0f;
		std::vector<BonePose> samples;
	};

	namespace Audio {
		inline SDL_AudioDeviceID device = 0;
		bool Initialize() {
			device = SDL_OpenAudioDevice(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, nullptr);
			if (!device) SDL_Log("Could not open audio device: %s", SDL_GetError());
			return device != 0;
		}
		void Shutdown() { if (device) SDL_CloseAudioDevice(device); device = 0; }
	}

	class SoundEmitter : public Component {
		struct Samples {
			std::vector<float> stereo;
			std::vector<float> mono;
		};
		struct Playback {
			SDL_AudioStream* stream = nullptr;
			std::shared_ptr<const Samples> samples;
			std::size_t position = 0;
			float left = 0.0f, right = 0.0f;
			float appliedSpeed = 0.0f;
			bool speedApplied = false;
			bool positional = true, looping = false, finished = false;
			std::string path;
			~Playback() { if (stream) SDL_DestroyAudioStream(stream); }
		};
		std::unique_ptr<Playback> playback;
		static void SDLCALL Supply(void* userdata, SDL_AudioStream* stream, int additional, int) {
			auto& sound = *static_cast<Playback*>(userdata);
			std::array<float, 2048> buffer;
			int frames = additional > 0 ? additional / 8 + (additional % 8 != 0) : 0;
			while (frames > 0 && !sound.finished) {
				int count = 0;
				const int limit = std::min(frames, 1024);
				const auto& mono = sound.samples->mono;
				const auto& stereo = sound.samples->stereo;
				while (count < limit) {
					if (sound.position >= mono.size()) {
						if (!sound.looping) { sound.finished = true; break; }
						sound.position = 0;
					}
					const std::size_t run = std::min<std::size_t>(limit - count, mono.size() - sound.position);
					if (sound.positional) {
						for (std::size_t index = 0; index < run; ++index) {
							const float sample = mono[sound.position + index];
							buffer[(count + index) * 2] = sample * sound.left;
							buffer[(count + index) * 2 + 1] = sample * sound.right;
						}
					}
					else {
						for (std::size_t index = 0; index < run; ++index) {
							buffer[(count + index) * 2] = stereo[(sound.position + index) * 2] * sound.left;
							buffer[(count + index) * 2 + 1] = stereo[(sound.position + index) * 2 + 1] * sound.right;
						}
					}
					sound.position += run;
					count += static_cast<int>(run);
				}
				if (!count || !SDL_PutAudioStreamData(stream, buffer.data(), count * 2 * sizeof(float))) break;
				frames -= count;
			}
		}
		struct Gains { float left, right; bool positional; };
		Gains CalculateGains(const Object* listener) const;
		float SanitizedSpeed() const { return std::isfinite(speed) ? std::clamp(speed, 0.01f, 100.0f) : 1.0f; }

		bool Start(const std::string& path, bool loop);
		public:
			float range = 10.0f;
			float volume = 1.0f;
			float speed = 1.0f;
			bool PlaySound(const std::string& path) { return Start(path, false); }
			bool LoopSound(const std::string& path) { return Start(path, true); }
			void StopSound() { playback.reset(); }
			void UpdateSound(const Object* listener);
	};

	class Animator : public Component {
		public:
			float blendDuration = 0.15f;
			float speed = 1.0f;
			float layerSpeed = 1.0f;
			bool Default(const std::string& path);
			bool PlayAnimation(const std::string& path, float duration = -1.0f);
			bool PlayAnimation(const std::string& path, const std::string& rootBone, float weight = 1.0f, const std::vector<std::string>& excludedBones = {});
			bool LoopAnimation(const std::string& path, float duration = -1.0f);
			bool SetAnimationMask(const std::string& rootBone, float weight = 1.0f, const std::vector<std::string>& excludedBones = {});
			void StopAnimationLayer(float duration = -1.0f);
			void StopAnimation();
			void Update(float deltaTime);
			bool HasPlayback() const { return !currentPath.empty(); }

		private:
			std::unordered_map<std::string, AnimationClip> clips;
			std::string currentPath;
			AnimationClip* currentClip = nullptr;
			AnimationClip* layerClip = nullptr;
			std::string defaultPath;
			bool looping = false;
			double time = 0.0;
			float blendTime = 0.0f;
			float blendLength = 0.0f;
			std::vector<BonePose> blendFrom;
			AnimationClip* previousClip = nullptr;
			std::string previousPath;
			double previousTime = 0.0;
			bool previousLooping = false;
			AnimationClip* layerPreviousClip = nullptr;
			double layerPreviousTime = 0.0;
			std::vector<float> layerPreviousMask;
			std::vector<BonePose> basePoses;
			std::string layerPath;
			std::string layerRoot;
			std::vector<std::string> layerExcludedBones;
			float layerWeight = 1.0f;
			double layerTime = 0.0;
			float layerBlendTime = 0.0f;
			float layerFadeTime = 0.0f;
			float layerFadeDuration = 0.0f;
			float maskBlendTime = 0.0f;
			bool layerFading = false;
			std::vector<float> layerMask;
			std::vector<float> maskFrom;
			std::vector<float> maskTarget;
			std::vector<int> maskExcludedIndices, resolvedExcluded;
			std::vector<std::uint8_t> maskIncluded, maskBlocked;
			Skeleton* maskSkeleton = nullptr;
			std::uint64_t maskTopologyVersion = 0;
			int maskRootIndex = -1;
			AnimationClip* Load(const std::string& path);
			bool Start(const std::string& path, bool loop, float duration);
			void UpdateBase(float deltaTime);
			void ClearBase();
			static double Duration(const AnimationClip& clip) { return static_cast<double>(clip.frameCount - 1) / clip.sampleRate; }
			static double Advance(const AnimationClip& clip, double time, double step, bool loop) {
				const double duration = Duration(clip);
				return loop && duration > 0.0 ? std::fmod(time + step, duration) : std::min(time + step, duration);
			}
			static BonePose SamplePose(const AnimationClip& clip, double time, std::size_t index) {
				const double frame = std::clamp(time * clip.sampleRate, 0.0, static_cast<double>(clip.frameCount - 1));
				const auto first = static_cast<std::uint32_t>(frame);
				const auto second = std::min(first + 1, clip.frameCount - 1);
				const std::size_t firstOffset = static_cast<std::size_t>(first) * clip.boneCount;
				if (first != second) return Math::InterpolatePose(clip.samples[firstOffset + index], clip.samples[static_cast<std::size_t>(second) * clip.boneCount + index], static_cast<float>(frame - first));
				BonePose pose = clip.samples[firstOffset + index];
				pose.rotation = Math::NormalizeQuaternion(pose.rotation);
				return pose;
			}
	};

	class TwoBoneIK : public Component {
		std::string rootName, middleName, tipName;
		static Vector4 Multiply(Vector4 a, Vector4 b) {
			return {a.w*b.x+a.x*b.w+a.y*b.z-a.z*b.y, a.w*b.y-a.x*b.z+a.y*b.w+a.z*b.x, a.w*b.z+a.x*b.y-a.y*b.x+a.z*b.w, a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z};
		}
		static Vector4 Inverse(Vector4 q) { return {-q.x, -q.y, -q.z, q.w}; }
		static Vector4 WorldRotation(const Skeleton& skeleton, int index, const Object& object) {
			Vector4 rotation{0, 0, 0, 1};
			for (int current = index; current >= 0; current = skeleton.bones[current].parentIndex) {
				const auto& bone = skeleton.bones[current];
				rotation = Multiply(bone.animated ? bone.animatedPose.rotation : Math::Quaternion(bone.poseTransform.rotation), rotation);
			}
			return Math::NormalizeQuaternion(Multiply(Math::Quaternion(object.transform.rotation), rotation));
		}

		static Vector4 Between(Vector3 from, Vector3 to) {
			from = Math::Normalize(from); to = Math::Normalize(to);
			const float dot = std::clamp(Math::Dot(from, to), -1.0f, 1.0f);
			if (dot < -0.9999f) {
				Vector3 axis = Math::Cross(from, std::abs(from.x) < 0.8f ? Vector3{1,0,0} : Vector3{0,1,0});
				axis = Math::Normalize(axis);
				return {axis.x, axis.y, axis.z, 0};
			}
			const Vector3 axis = Math::Cross(from, to);
			return Math::NormalizeQuaternion({axis.x, axis.y, axis.z, 1.0f + dot});
		}
		static void RotateBone(Skeleton& skeleton, int index, const Object& object, Vector4 delta, float weight) {
			auto& bone = skeleton.bones[index];
			if (!bone.animated) {
				bone.animatedPose = {bone.poseTransform.position, Math::Quaternion(bone.poseTransform.rotation), bone.poseTransform.scale};
				bone.animated = true;
			}
			const Vector4 parent = bone.parentIndex >= 0 ? WorldRotation(skeleton, bone.parentIndex, object) : Math::Quaternion(object.transform.rotation);
			const Vector4 localDelta = Multiply(Multiply(Inverse(parent), delta), parent);
			const Vector4 target = Math::NormalizeQuaternion(Multiply(localDelta, bone.animatedPose.rotation));
			bone.animatedPose.rotation = Math::InterpolateQuaternion(bone.animatedPose.rotation, target, weight);
			skeleton.MarkPoseDirty();
		}
		public:
			Vector3 targetPosition{};
			Vector3 targetRotation{};
			Vector3 hintPosition{};
			float positionWeight = 1.0f;
			float rotationWeight = 0.0f;
			float hintWeight = 0.0f;
			bool Configure(const std::string& root, const std::string& middle, const std::string& tip) {
				rootName = root; middleName = middle; tipName = tip;
				auto* skeleton = owner ? owner->GetComponent<Skeleton>() : nullptr;
				if (!skeleton) return false;
				const int a = skeleton->FindBone(root), b = skeleton->FindBone(middle), c = skeleton->FindBone(tip);
				return a >= 0 && b >= 0 && c >= 0 && skeleton->bones[b].parentIndex == a && skeleton->bones[c].parentIndex == b;
			}
			void Solve();
	};

	bool Skeleton::BoneWorldPosition(const std::string& name, Vector3& position) {
		const int index = FindBone(name);
		if (index < 0 || !owner) return false;
		const auto& matrix = PoseGlobalMatrices()[index];
		position = Math::TransformPoint(Math::Model(owner->transform), {matrix.values[12], matrix.values[13], matrix.values[14]});
		return true;
	}

	bool Skeleton::BoneWorldRotation(const std::string& name, Vector3& rotation) {
		const int index = FindBone(name);
		if (index < 0 || !owner) return false;
		const auto matrix = Math::MultiplyAffine(Math::Model(owner->transform), PoseGlobalMatrices()[index]);
		Vector3 axes[3];
		for (int i = 0; i < 3; ++i) axes[i] = Math::Normalize({matrix.values[i*4], matrix.values[i*4+1], matrix.values[i*4+2]});
		rotation = Math::RotationFromAxes(axes);
		return true;
	}

	void TwoBoneIK::Solve() {
		if (!owner) return;
		auto* skeleton = owner->GetComponent<Skeleton>();
		if (!skeleton) return;
		const int root = skeleton->FindBone(rootName), middle = skeleton->FindBone(middleName), tip = skeleton->FindBone(tipName);
		if (root < 0 || middle < 0 || tip < 0 || skeleton->bones[middle].parentIndex != root || skeleton->bones[tip].parentIndex != middle) return;
		const float weight = std::isfinite(positionWeight) ? std::clamp(positionWeight, 0.0f, 1.0f) : 0.0f;
		const float rotateWeight = std::isfinite(rotationWeight) ? std::clamp(rotationWeight, 0.0f, 1.0f) : 0.0f;
		if (weight <= 0.0f && rotateWeight <= 0.0f) return;
		if (weight > 0.0f && std::isfinite(targetPosition.x) && std::isfinite(targetPosition.y) && std::isfinite(targetPosition.z)) {
			const auto model = Math::Model(owner->transform);
			auto position = [&](const std::vector<Math::Matrix4>& globals, int index) {
				const auto& matrix = globals[index];
				return Math::TransformPoint(model, {matrix.values[12], matrix.values[13], matrix.values[14]});
			};
			const auto& initialGlobals = skeleton->PoseGlobalMatrices();
			const Vector3 a = position(initialGlobals, root);
			Vector3 b = position(initialGlobals, middle), c = position(initialGlobals, tip);
			const float upper = std::sqrt(Math::Dot(Math::Subtract(b,a), Math::Subtract(b,a)));
			const float lower = std::sqrt(Math::Dot(Math::Subtract(c,b), Math::Subtract(c,b)));
			const Vector3 blendedTarget = Math::Add(c, Math::Scale(Math::Subtract(targetPosition, c), weight));
			const Vector3 target = Math::Subtract(blendedTarget, a);
			const float distance = std::sqrt(Math::Dot(target,target));
			if (upper > 0.00001f && lower > 0.00001f && distance > 0.00001f) {
				const Vector3 direction = Math::Scale(target, 1.0f / distance);
				Vector3 bend = Math::Subtract(Math::Subtract(b,a), Math::Scale(direction, Math::Dot(Math::Subtract(b,a), direction)));
				if (std::isfinite(hintWeight) && hintWeight > 0.0f && std::isfinite(hintPosition.x) && std::isfinite(hintPosition.y) && std::isfinite(hintPosition.z)) {
					const Vector3 offset = Math::Subtract(hintPosition,a);
					const Vector3 hint = Math::Normalize(Math::Subtract(offset, Math::Scale(direction, Math::Dot(offset,direction))));
					const float h = std::clamp(hintWeight, 0.0f, 1.0f);
					if (Math::Dot(hint,hint) > 0.0f) bend = Math::Add(Math::Scale(Math::Normalize(bend), 1.0f-h), Math::Scale(hint,h));
				}
				if (Math::Dot(bend,bend) < 0.000001f) bend = Math::Cross(direction, std::abs(direction.z) < 0.9f ? Vector3{0,0,1} : Vector3{1,0,0});
				bend = Math::Normalize(bend);
				const float reach = std::clamp(distance, std::abs(upper-lower) + 0.000001f, upper+lower-0.000001f);
				const float along = (upper*upper + reach*reach - lower*lower) / (2.0f * reach);
				const float side = std::sqrt(std::max(0.0f, upper*upper-along*along));
				const Vector3 desiredMiddle = Math::Add(a, Math::Add(Math::Scale(direction,along), Math::Scale(bend,side)));
				const Vector3 reachableTarget = Math::Add(a, Math::Scale(direction, reach));
				RotateBone(*skeleton, root, *owner, Between(Math::Subtract(b,a), Math::Subtract(desiredMiddle,a)), 1.0f);
				const auto& updatedGlobals = skeleton->PoseGlobalMatrices();
				b = position(updatedGlobals, middle); c = position(updatedGlobals, tip);
				RotateBone(*skeleton, middle, *owner, Between(Math::Subtract(c,b), Math::Subtract(reachableTarget,b)), 1.0f);
			}
		}
		if (rotateWeight > 0.0f && std::isfinite(targetRotation.x) && std::isfinite(targetRotation.y) && std::isfinite(targetRotation.z)) {
			const Vector4 current = WorldRotation(*skeleton, tip, *owner);
			RotateBone(*skeleton, tip, *owner, Multiply(Math::Quaternion(targetRotation), Inverse(current)), rotateWeight);
		}
	}

	void Object::PrepareIK() {
		if (!GetComponent<TwoBoneIK>()) return;
		auto* skeleton = GetComponent<Skeleton>();
		if (!skeleton) return;
		if (ikPoseRevision && ikPoseRevision == skeleton->poseRevision && ikBasePoses.size() == skeleton->bones.size()) {
			for (std::size_t i = 0; i < skeleton->bones.size(); ++i) {
				skeleton->bones[i].animatedPose = ikBasePoses[i];
				skeleton->bones[i].animated = ikBaseAnimated[i];
			}
			skeleton->MarkPoseDirty();
		}
		ikBasePoses.resize(skeleton->bones.size());
		ikBaseAnimated.resize(skeleton->bones.size());
		for (std::size_t i = 0; i < skeleton->bones.size(); ++i) {
			ikBasePoses[i] = skeleton->bones[i].animatedPose;
			ikBaseAnimated[i] = skeleton->bones[i].animated;
		}
		ikPoseRevision = 0;
	}

	void Object::SolveIK() {
		if (!GetComponent<TwoBoneIK>()) return;
		for (auto& component : components) if (auto* ik = dynamic_cast<TwoBoneIK*>(component.get())) ik->Solve();
		if (auto* skeleton = GetComponent<Skeleton>(); skeleton && !ikBasePoses.empty()) ikPoseRevision = skeleton->poseRevision;
	}

	struct FogDensityInput {
		enum class Encoding : std::uint32_t { ExponentialHeight, SampledGrid };
		Encoding encoding = Encoding::SampledGrid;
		Math::Bounds bounds;
		float density = 0.0f;
		float height = 0.0f;
		float falloff = 0.0f;
		float endDistance = 0.0f;
		std::uint32_t width = 0;
		std::uint32_t heightSamples = 0;
		std::uint32_t depth = 0;
		std::vector<float> samples;
		std::uint64_t revision = 0;
	};

	class FogDensitySource {
		public:
			virtual const FogDensityInput& GetFogDensityInput() const = 0;
			virtual ~FogDensitySource() = default;
	};

	namespace Graphics {
		void PrepareScene(Scene& scene);
		void BakeLighting(Scene& scene);
	}

	class Scene {
		public:
			explicit Scene(std::string name) : name(std::move(name)) {}
			bool ValidateLighting();
			int LightingChannel(const Object* object) const {
				const auto found = lightingChannels.find(object);
				return found == lightingChannels.end() ? -2 : found->second;
			}
			std::string name;
			Camera* activeCamera = nullptr;
			Object* soundListener = nullptr;
			Vector3 gravity{0.0f, 0.0f, -9.81f};
			int cellSize = 20;
			int anisotropy = 0;
			int mapResolution = 4096;
			float mapDensity = 64.0f;
			int reflectionResolution = 128;
			int shadowResolution = 1024;
			bool ambientLight = true;
			Vector3 ambientLightUp{1.0f, 1.0f, 1.0f};
			Vector3 ambientLightDown{1.0f, 1.0f, 1.0f};
			float exposure = 1.0f;
			bool tonemapping = true;
			bool fogEnabled = false;
			bool fogVolumetric = false;
			float fogQuality = 1.0f;
			float fogIntensity = 1.0f;
			float fogHeight = 10.0f;
			float fogFalloff = 0.1f;
			bool debugMode = false;
			Vector3 fogColor;
			Vector3 backgroundColor;

			template <typename T = Object>
			T& CreateObject(std::string name) {
				objects.push_back(std::make_unique<T>(std::move(name)));
				objects.back()->scene = this;
				if (appActive) objects.back()->initializedForApp = false;
				if constexpr (std::is_base_of_v<FogDensitySource, T>) fogSources.emplace_back(objects.back().get(), static_cast<T*>(objects.back().get()));
				return static_cast<T&>(*objects.back());
			}

			template <typename T>
			void AddObject(std::unique_ptr<T> object) {
				if constexpr (std::is_base_of_v<FogDensitySource, T>) fogSources.emplace_back(object.get(), object.get());
				objects.push_back(std::move(object));
				objects.back()->scene = this;
				if (appActive) objects.back()->initializedForApp = false;
			}

			Object* Find(const std::string& name) {
				for (auto& object : objects) {
					if (object->name == name) return object.get();
				}
				return nullptr;
			}

			void SelectFirstCamera() {
				activeCamera = nullptr;
				for (auto& object : objects) {
					if (auto* camera = object->GetComponent<Camera>()) {
						activeCamera = camera;
						break;
					}
				}
			}

			void UpdateTransforms() {
				++transformGeneration;
				for (auto& object : objects) object->UpdateWorldTransform(transformGeneration);
			}

			void SetAppActive(bool active) {
				appActive = active;
				if (!active) for (auto& object : objects) object->initializedForApp = true;
			}

			const std::vector<std::pair<Object*, const FogDensitySource*>>& FogSources() const { return fogSources; }

			std::vector<std::unique_ptr<Object>>& Objects() {
				return objects;
			}

			void CollectDeleted() {
				std::size_t deletedCount = 0;
				bool lightingDeleted = false;
				for (auto& object : objects) if (object->deleteRequested) {
					++deletedCount;
					lightingDeleted = lightingDeleted || lightingChannels.count(object.get()) || object->bakedLighting;
					if (activeCamera && activeCamera->owner == object.get()) activeCamera = nullptr;
					if (soundListener == object.get()) soundListener = nullptr;
					if (object->parent) object->SetParent(nullptr);
				}
				if (!deletedCount) return;
				if (lightingDeleted) ClearLighting();
				fogSources.erase(std::remove_if(fogSources.begin(), fogSources.end(), [](const auto& source) { return source.first->deleteRequested; }), fogSources.end());
				retiredObjects.reserve(retiredObjects.size() + deletedCount);
				std::size_t destination = 0;
				for (std::size_t index = 0; index < objects.size(); ++index) {
					if (objects[index]->deleteRequested) retiredObjects.push_back(std::move(objects[index]));
					else {
						if (destination != index) objects[destination] = std::move(objects[index]);
						++destination;
					}
				}
				objects.resize(destination);
			}
			Object* ResolveSoundListener() const {
				if (!soundListener) return nullptr;
				for (const auto& object : objects) if (object.get() == soundListener) return object.get();
				return nullptr;
			}
			const std::vector<std::unique_ptr<Object>>& RetiredObjects() const { return retiredObjects; }
			const std::vector<std::shared_ptr<const ReflectionCapture>>& ReflectionCaptures() const { return reflectionCaptures; }
			void ReleaseDeleted() { retiredObjects.clear(); }

		private:
			void ClearLighting() {
				hasLightingState = false;
				lightingMeshes.clear();
				lightingLights.clear();
				lightingChannels.clear();
				reflectionCaptures.clear();
				for (auto& object : objects) {
					if (object->bakedLighting && !object->SetBakedLighting(nullptr)) object->bakedLighting.reset();
				}
			}
			struct LightingMeshState {
				Object* object = nullptr;
				const Mesh* mesh = nullptr;
				MeshRevision revision;
				Vector3 position, rotation, scale;
			};
			struct LightingLightState {
				Object* object = nullptr;
				Light light;
				Vector3 position, rotation;
			};
			std::vector<LightingMeshState> lightingMeshes;
			std::vector<LightingLightState> lightingLights;
			std::unordered_map<const Object*, int> lightingChannels;
			std::vector<std::shared_ptr<const ReflectionCapture>> reflectionCaptures;
			bool hasLightingState = false;
			bool CaptureLightingState();
			bool BakeLighting(const std::filesystem::path& file);
			bool LoadLighting(const std::filesystem::path& file);
			friend void Graphics::PrepareScene(Scene& scene);
			friend void Graphics::BakeLighting(Scene& scene);
			std::vector<std::unique_ptr<Object>> objects;
			std::vector<std::unique_ptr<Object>> retiredObjects;
			bool appActive = false;
			std::uint64_t transformGeneration = 0;
			std::vector<std::pair<Object*, const FogDensitySource*>> fogSources;
	};

	bool SoundEmitter::Start(const std::string& path, bool loop) {
		if (playback && loop) {
			SDL_LockAudioStream(playback->stream);
			const bool same = playback->looping && !playback->finished && playback->path == path;
			SDL_UnlockAudioStream(playback->stream);
			if (same) return true;
		}
		if (!Audio::device) { SDL_Log("Audio device is not initialized"); return false; }
		static std::unordered_map<std::string, std::shared_ptr<const Samples>> cache;
		auto& samples = cache[path];
		if (!samples) {
			SDL_AudioSpec source{};
			Uint8* data = nullptr;
			Uint32 length = 0;
			const std::filesystem::path resolved(path);
			if (!SDL_LoadWAV(resolved.string().c_str(), &source, &data, &length) && (!resolved.is_relative() || !SDL_LoadWAV((ResourceDirectory() / resolved).string().c_str(), &source, &data, &length))) {
				SDL_Log("Could not load sound %s: %s", path.c_str(), SDL_GetError());
				cache.erase(path);
				return false;
			}
			const SDL_AudioSpec format{SDL_AUDIO_F32, 2, 48000};
			Uint8* converted = nullptr;
			int convertedLength = 0;
			const bool ok = length <= static_cast<Uint32>(std::numeric_limits<int>::max()) && SDL_ConvertAudioSamples(&source, data, static_cast<int>(length), &format, &converted, &convertedLength);
			SDL_free(data);
			if (!ok || convertedLength < 8) {
				SDL_free(converted);
				SDL_Log("Could not convert sound %s: %s", path.c_str(), SDL_GetError());
				cache.erase(path);
				return false;
			}
			auto loaded = std::make_shared<Samples>();
			const float* values = reinterpret_cast<const float*>(converted);
			loaded->stereo.assign(values, values + convertedLength / sizeof(float));
			SDL_free(converted);
			loaded->mono.resize(loaded->stereo.size() / 2);
			for (std::size_t i = 0; i < loaded->mono.size(); ++i) loaded->mono[i] = (loaded->stereo[i * 2] + loaded->stereo[i * 2 + 1]) * 0.5f;
			samples = std::move(loaded);
		}
		auto next = std::make_unique<Playback>();
		const SDL_AudioSpec format{SDL_AUDIO_F32, 2, 48000};
		next->samples = samples;
		next->looping = loop;
		next->path = path;
		const Object* listener = owner && owner->scene ? owner->scene->ResolveSoundListener() : nullptr;
		const Gains gains = CalculateGains(listener);
		next->left = gains.left; next->right = gains.right; next->positional = gains.positional;
		next->stream = SDL_CreateAudioStream(&format, nullptr);
		next->appliedSpeed = SanitizedSpeed();
		if (!next->stream || !SDL_SetAudioStreamFrequencyRatio(next->stream, next->appliedSpeed) || !SDL_SetAudioStreamGetCallback(next->stream, Supply, next.get()) || !SDL_BindAudioStream(Audio::device, next->stream)) {
			SDL_Log("Could not start sound %s: %s", path.c_str(), SDL_GetError());
			return false;
		}
		next->speedApplied = true;
		playback = std::move(next);
		return true;
	}

	SoundEmitter::Gains SoundEmitter::CalculateGains(const Object* listener) const {
		float gain = std::isfinite(volume) ? std::clamp(volume, 0.0f, 1.0f) : 0.0f;
		float pan = 0.0f;
		const bool positional = range > 0.0f;
		if (positional) {
			if (!listener || !owner) gain = 0.0f;
			else {
				const Vector3 offset = Math::Subtract(owner->transform.position, listener->transform.position);
				const float distance = std::sqrt(Math::Dot(offset, offset));
				gain *= std::clamp(1.0f - distance / range, 0.0f, 1.0f);
				if (gain > 0.0f && distance > 0.0001f) {
					const float y = listener->transform.rotation.y * Math::degreesToRadians, z = listener->transform.rotation.z * Math::degreesToRadians;
					const float cy = std::cos(y);
					const Vector3 right{std::cos(z) * cy, std::sin(z) * cy, -std::sin(y)};
					pan = std::clamp(Math::Dot(offset, right) / distance, -1.0f, 1.0f);
				}
			}
		}
		return {gain * (pan > 0.0f ? 1.0f - pan : 1.0f), gain * (pan < 0.0f ? 1.0f + pan : 1.0f), positional};
	}

	void SoundEmitter::UpdateSound(const Object* listener) {
		if (!playback) return;
		const float requestedSpeed = SanitizedSpeed();
		if (!playback->speedApplied || playback->appliedSpeed != requestedSpeed) {
			playback->speedApplied = SDL_SetAudioStreamFrequencyRatio(playback->stream, requestedSpeed);
			if (playback->speedApplied) playback->appliedSpeed = requestedSpeed;
		}
		const Gains gains = CalculateGains(listener);
		SDL_LockAudioStream(playback->stream);
		playback->positional = gains.positional;
		playback->left = gains.left;
		playback->right = gains.right;
		SDL_UnlockAudioStream(playback->stream);
	}

	namespace Graphics::Shaders {
		extern const std::string particleVertexModifierSource;
	}

	class ParticleSystem : public Object {
		struct Particle {
			Vector3 velocity;
			float age = 0.0f;
		};

		std::vector<Particle> particles;
		std::vector<Particle> sortedParticles;
		std::vector<MeshInstance> sortedInstances;
		std::vector<std::pair<float, std::size_t>> order;
		std::mt19937 random;
		float emissionRemainder = 0.0f;
		std::size_t pendingBurst = 0;

		public:
			float rate = 24.0f;
			float lifetime = 1.0f;
			float speed = 1.0f;
			float spread = 0.0f;
			float orbitSpeed = 0.0f;
			float orbitRadius = 0.0f;
			float radialSpeed = 0.0f;
			bool billboard = true;
			float sizeStart = 0.1f;
			float sizeEnd = 0.1f;
			std::size_t maxParticles = 256;
			Vector3 direction{0.0f, 0.0f, 1.0f};
			Vector4 colorStart{1.0f, 1.0f, 1.0f, 1.0f};
			Vector4 colorEnd{-1.0f, -1.0f, -1.0f, 1.0f};
			Material material;
			using Object::Object;

			void Emit(std::size_t count) { pendingBurst = std::min(maxParticles, pendingBurst + count); }

			void Initialize() override {
				renderStatic = false;
				auto& mesh = AddComponent<Mesh>();
				mesh.data = Primitive::Plane.Mesh();
				mesh.material = material;
				mesh.material.vertexModifierSource = Graphics::Shaders::particleVertexModifierSource;
				mesh.instanced = true;
				mesh.cullBackfaces = false;
				particles.reserve(maxParticles);
				mesh.instances.reserve(maxParticles);
			}

			void Update() override {
				auto& mesh = *GetComponent<Mesh>();
				const float deltaTime = Time::deltaTime;
				const Vector3 axis = Math::Normalize(direction);
				const bool orbitActive = orbitSpeed != 0.0f && Math::Dot(axis, axis) > 0.0f;
				const float orbitAngle = orbitSpeed * deltaTime;
				const float cosine = orbitActive ? std::cos(orbitAngle) : 1.0f, sine = orbitActive ? std::sin(orbitAngle) : 0.0f;
				const float oneMinusCosine = 1.0f - cosine;
				const float sizeDelta = sizeEnd - sizeStart;
				const Vector4 targetColor = colorEnd.x >= 0.0f ? colorEnd : colorStart;
				const Vector4 colorDelta{targetColor.x - colorStart.x, targetColor.y - colorStart.y, targetColor.z - colorStart.z, targetColor.w - colorStart.w};
				bool changed = !particles.empty();
				for (std::size_t index = 0; index < particles.size();) {
					Particle& particle = particles[index];
					particle.age += deltaTime;
					if (particle.age >= lifetime) {
						particles[index] = particles.back();
						particles.pop_back();
						mesh.instances[index] = mesh.instances.back();
						mesh.instances.pop_back();
						continue;
					}
					auto& position = mesh.instances[index].position;
					if (orbitActive) {
						auto rotate = [&](Vector3 value) {
							return Math::Add(Math::Add(Math::Scale(value, cosine), Math::Scale(Math::Cross(axis, value), sine)), Math::Scale(axis, Math::Dot(axis, value) * oneMinusCosine));
						};
						position = rotate(position);
						particle.velocity = rotate(particle.velocity);
					}
					position += particle.velocity * deltaTime;
					const float age = particle.age / lifetime;
					const float particleSize = sizeStart + sizeDelta * age;
					mesh.instances[index].scale.x = particleSize;
					mesh.instances[index].scale.y = particleSize;
					auto& data = mesh.instances[index].customData;
					data[0] = colorStart.x + colorDelta.x * age;
					data[1] = colorStart.y + colorDelta.y * age;
					data[2] = colorStart.z + colorDelta.z * age;
					data[3] = colorStart.w + colorDelta.w * age;
					++index;
				}
				emissionRemainder += std::max(rate, 0.0f) * deltaTime;
				const std::size_t scheduled = static_cast<std::size_t>(emissionRemainder);
				emissionRemainder -= static_cast<float>(scheduled);
				const std::size_t available = maxParticles > particles.size() ? maxParticles - particles.size() : 0;
				const std::size_t count = std::min(available, scheduled + pendingBurst);
				pendingBurst = 0;
				if (count) {
					const Vector3 launchDirection = axis;
					std::uniform_real_distribution<float> deviation(-spread, spread);
					std::uniform_real_distribution<float> angle(0.0f, 6.2831853f);
					Vector3 orbitRight, orbitUp;
					if (orbitRadius > 0.0f) {
						const Vector3 reference = std::abs(axis.z) < 0.9f ? Vector3{0, 0, 1} : Vector3{0, 1, 0};
						orbitRight = Math::Normalize(Math::Cross(reference, axis));
						orbitUp = Math::Cross(axis, orbitRight);
					}
					for (std::size_t index = 0; index < count; ++index) {
						Vector3 travel = launchDirection;
						if (spread > 0.0f) travel = Math::Normalize(Math::Add(travel, {deviation(random), deviation(random), deviation(random)}));
						particles.push_back({Math::Scale(travel, speed), 0.0f});
						MeshInstance instance{};
						if (orbitRadius > 0.0f) {
							const float theta = angle(random);
							const Vector3 radial = Math::Add(Math::Scale(orbitRight, std::cos(theta)), Math::Scale(orbitUp, std::sin(theta)));
							instance.position = Math::Scale(radial, orbitRadius);
							particles.back().velocity += Math::Scale(radial, radialSpeed);
						}
						instance.scale = {sizeStart, sizeStart, sizeStart};
						instance.customData[0] = colorStart.x;
						instance.customData[1] = colorStart.y;
						instance.customData[2] = colorStart.z;
						instance.customData[3] = colorStart.w;
						mesh.instances.push_back(instance);
					}
					changed = true;
				}
				if (!changed) return;
				if (billboard && scene && scene->activeCamera && scene->activeCamera->owner) {
					Vector3 facing = scene->activeCamera->owner->transform.rotation;
					facing.x -= 90.0f;
					const Vector3 rotation = Math::RelativeRotation(transform.rotation, facing);
					for (auto& instance : mesh.instances) instance.rotation = rotation;
				}
				else if (!billboard) for (auto& instance : mesh.instances) instance.rotation = {};
				if (material.transparent && scene && scene->activeCamera && scene->activeCamera->owner && particles.size() > 1) {
					const auto& camera = scene->activeCamera->owner->transform;
					const auto model = Math::Model(transform);
					const Vector3 forward = camera.Forward();
					order.clear();
					order.reserve(particles.size());
					for (std::size_t i = 0; i < particles.size(); ++i) {
						const Vector3 position = Math::TransformPoint(model, mesh.instances[i].position);
						order.emplace_back(Math::Dot(Math::Subtract(position, camera.position), forward), i);
					}
					std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
						const bool finiteA = std::isfinite(a.first), finiteB = std::isfinite(b.first);
						if (finiteA != finiteB) return finiteA;
						if (finiteA && a.first != b.first) return a.first > b.first;
						return a.second < b.second;
					});
					sortedParticles.clear();
					sortedInstances.clear();
					sortedParticles.reserve(particles.size());
					sortedInstances.reserve(mesh.instances.size());
					for (const auto& [depth, index] : order) {
						sortedParticles.push_back(particles[index]);
						sortedInstances.push_back(mesh.instances[index]);
					}
					particles.swap(sortedParticles);
					mesh.instances.swap(sortedInstances);
				}
				mesh.MarkInstancesDirty();
			}
	};


	namespace Graphics::Shaders {
		extern const std::string waterVertexModifierSource;
		extern const std::string waterSurfaceSource;
	}

	namespace Graphics {
		void EnsureGeneratedTexture(const std::string& name, int width, int height, std::vector<std::uint8_t> (*generate)());
	}

	class WaterBody : public Object {
		static constexpr int resolution = 128;
		static constexpr int tile = resolution + 2;
		using Complex = std::complex<float>;

		static std::vector<std::uint8_t> BakeSpectrum() {
			constexpr int n = resolution, count = n * n, frames = 64;
			constexpr float tau = 6.28318530718f, dk = tau / 160.0f;
			constexpr float wind = 10.0f, age = 0.84f, peakK = 9.81f * age * age / (wind * wind);
			auto omega = [](float k) { return std::sqrt(9.81f * k * (1.0f + k * k / (370.0f * 370.0f))); };
			const float cp = omega(peakK) / peakK;
			const float friction = 0.41f * wind / std::log(10.0f / (0.000037f * wind * wind / 9.81f * std::pow(wind / cp, 0.9f)));
			const float sigma = 0.08f * (1.0f + 4.0f / (age * age * age));
			const float capillaryCoefficient = 0.005f * (1 + (friction >= 0.23f ? 3 : 1) * std::log(friction / 0.23f));
			const float spreadLog = std::log(2.0f) / 4;
			struct Mode { Complex seed; int rate; float x, y; };
			std::vector<int> opposite(count);
			for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) opposite[y * n + x] = (n - y) % n * n + (n - x) % n;
			std::vector<Mode> modes(count);
			std::mt19937 random(48271);
			std::uniform_real_distribution<float> phase(0.0f, tau);
			for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
				if ((!x && !y) || x == n / 2 || y == n / 2) continue;
				const float kx = (x < n / 2 ? x : x - n) * dk, ky = (y < n / 2 ? y : y - n) * dk;
				const float k = std::hypot(kx, ky), dispersion = omega(k), c = dispersion / k, ratio = std::sqrt(k / peakK) - 1.0f;
				const float cutoff = std::exp(-1.25f * peakK * peakK / (k * k));
				const float peakShape = std::pow(1.7f, std::exp(-0.5f * ratio * ratio * sigma * sigma));
				const float gravity = 0.003f * std::sqrt(age) * cp / c * cutoff * peakShape * std::exp(-age * ratio / std::sqrt(10.0f));
				const float capillaryOffset = k / 370.0f - 1;
				const float capillary = capillaryCoefficient * 0.23f / c * std::exp(-0.25f * (capillaryOffset * capillaryOffset)) * cutoff;
				const float spread = std::tanh(spreadLog + 4 * std::pow(c / cp, 2.5f) + 0.13f * friction / 0.23f * std::pow(0.23f / c, 2.5f));
				const float density = (gravity + capillary) * (1 + spread * (2 * kx * kx / (k * k) - 1)) / (tau * k * k * k * k);
				modes[y * n + x] = {std::polar(std::sqrt(density * 0.5f) * dk, phase(random)), static_cast<int>(std::round(dispersion * 16 / tau)), kx / k, ky / k};
			}

			std::array<Complex, n> roots;
			std::array<int, n> reverse{};
			for (int i = 0; i < n; ++i) {
				roots[i] = std::polar(1.0f, tau * i / n);
				reverse[i] = (reverse[i / 2] >> 1) | ((i & 1) * (n / 2));
			}
			auto inverse = [&](Complex* line, int stride) {
				for (int i = 0; i < n; ++i) if (i < reverse[i]) std::swap(line[i * stride], line[reverse[i] * stride]);
				for (int half = 1; half < n; half *= 2) {
					for (int start = 0; start < n; start += 2 * half) for (int j = 0; j < half; ++j) {
						auto& a = line[(start + j) * stride];
						auto& b = line[(start + j + half) * stride];
						const Complex odd = b * roots[j * n / (2 * half)];
						b = a - odd;
						a += odd;
					}
				}
			};
			std::vector<Complex> evolved(count), height(count), field(count);
			std::vector<float> samples(frames * 3 * count);
			float peak = 0.0f;
			for (int frame = 0; frame < frames; ++frame) {
				for (int i = 0; i < count; ++i) evolved[i] = modes[i].seed * std::conj(roots[(modes[i].rate * frame % frames) * (n / frames)]);
				for (int i = 0; i < count; ++i) height[i] = evolved[i] + std::conj(evolved[opposite[i]]);
				for (int plane = 0; plane < 3; ++plane) {
					for (int i = 0; i < count; ++i) field[i] = plane == 0 ? height[i] : height[i] * Complex(0, plane == 1 ? modes[i].x : modes[i].y);
					for (int row = 0; row < n; ++row) inverse(field.data() + row * n, 1);
					for (int col = 0; col < n; ++col) inverse(field.data() + col, n);
					float* values = samples.data() + (frame * 3 + plane) * count;
					for (int i = 0; i < count; ++i) {
						values[i] = field[i].real();
						peak = std::max(peak, std::abs(values[i]));
					}
				}
			}
			const float scale = 127.5f / peak;
			auto encode = [scale](float value) { return static_cast<std::uint8_t>(std::clamp(value * scale + 128.0f, 0.0f, 255.0f)); };
			std::array<int, tile> wrapped, next, previous;
			for (int i = 0; i < tile; ++i) {
				wrapped[i] = (i + n - 1) % n;
				next[i] = (wrapped[i] + 1) % n;
				previous[i] = (wrapped[i] + n - 1) % n;
			}
			std::vector<std::uint8_t> pixels(tile * 24 * tile * 8 * 4);
			for (int frame = 0; frame < frames; ++frame) for (int plane = 0; plane < 3; ++plane) {
				const float* values = samples.data() + (frame * 3 + plane) * count;
				for (int y = 0; y < tile; ++y) for (int x = 0; x < tile; ++x) {
					const int col = wrapped[x], row = wrapped[y];
					const int pixel = ((frame / 8 * tile + y) * tile * 24 + (plane * 8 + frame % 8) * tile + x) * 4;
					pixels[pixel] = encode(values[row * n + col]);
					pixels[pixel + 1] = encode(values[row * n + next[x]] - values[row * n + previous[x]]);
					pixels[pixel + 2] = encode(values[next[y] * n + col] - values[previous[y] * n + col]);
					pixels[pixel + 3] = 255;
				}
			}
			return pixels;
		}

		public:
			using Object::Object;
			float choppiness = 1.0f;
			float size = 160.0f;
			float direction = 0.0f;
			Vector4 color{0.01f, 0.06f, 0.18f, 0.5f};
			bool foam = true;

			void Initialize() override {
				if (!std::isfinite(size) || size <= 0.0f || !std::isfinite(choppiness) || !std::isfinite(direction) || !std::isfinite(color.w)) return;
				if (!std::isfinite(transform.scale.x) || transform.scale.x == 0.0f || !std::isfinite(transform.scale.y) || transform.scale.y == 0.0f || !std::isfinite(transform.scale.z) || transform.scale.z < 0.0f) return;
				const float patch = std::max(size, 0.01f);
				const float chop = std::clamp(choppiness, 0.0f, 2.5f);
				const float angle = direction * Math::degreesToRadians;
				const float windX = std::cos(angle), windY = std::sin(angle);
				auto divisions = [&](float extent) {
					return static_cast<int>(std::clamp(std::ceil(std::abs(extent) / patch * 48.0f), 1.0f, 448.0f));
				};
				const int columns = divisions(transform.scale.x);
				const int rows = divisions(transform.scale.y);
				MeshData data = Detail::RectangularPlane(columns, rows);
				auto& mesh = AddComponent<Mesh>();
				mesh.data = std::move(data);
				mesh.material.baseColor = {color.x, color.y, color.z};
				mesh.material.roughness = 0.30f;
				mesh.material.depthSurfaceSource = Graphics::Shaders::waterSurfaceSource;
				Graphics::EnsureGeneratedTexture("generated:water-spectrum", tile * 24, tile * 8, BakeSpectrum);
				mesh.material.displacementTexturePath = "generated:water-spectrum";
				mesh.material.normalTexturePath = mesh.material.displacementTexturePath;
				mesh.material.displacementScale = 0.0f;
				mesh.material.normalScale = 0.0f;
				mesh.material.customData = {0.35f, 0.0f, foam ? 1.0f : 0.0f, std::max(color.w, 0.0f), windX, windY, chop};
				mesh.castShadows = false;
				mesh.material.vertexModifierSource = Graphics::Shaders::waterVertexModifierSource;
				auto& vertexSource = mesh.material.vertexModifierSource;
				auto replaceMarker = [&](const char* marker, float value) {
					const std::string replacement = std::to_string(value);
					const auto length = std::char_traits<char>::length(marker);
					for (auto position = vertexSource.find(marker); position != std::string::npos; position = vertexSource.find(marker, position + replacement.size())) {
						vertexSource.replace(position, length, replacement);
					}
				};
				replaceMarker("PATCH_METRES", patch);
				replaceMarker("CHOP", chop);
				replaceMarker("WIND_X", windX);
				replaceMarker("WIND_Y", windY);
				mesh.vertexAnimated = true;
				const float padding = 0.707107f * chop * transform.scale.z;
				mesh.vertexBoundsPadding = {padding / std::abs(transform.scale.x), padding / std::abs(transform.scale.y), 0.5f};
			}
	};


	namespace Physics { std::vector<Vector3> ColliderDebugLines(Scene& scene); }

	namespace {
		inline constexpr std::array<std::string Material::*, 5> materialTexturePaths{
			&Material::baseTexturePath, &Material::normalTexturePath, &Material::ormTexturePath,
			&Material::displacementTexturePath, &Material::displacementMaskTexturePath
		};

		struct S3DRecord {
			std::string name;
			std::string source;
			std::uint8_t type;
			float probeDistance = 0.0f;
			std::vector<std::pair<std::string, std::string>> parameters;
			Transform transform;
			MeshData data;
			std::vector<Material> materials;
			std::vector<MeshSection> sections;
			std::vector<Bone> bones;
			Light light;
		};

		class S3DReader {
			std::vector<std::uint8_t> data;
			std::size_t offset = 0;
			std::filesystem::path path;

			public:
				bool ok = false;

				explicit S3DReader(const std::string& fileName) : path(fileName) {
					std::ifstream file(path, std::ios::binary | std::ios::ate);
					if (!file && path.is_relative()) {
						path = ResourceDirectory() / path;
						file.open(path, std::ios::binary | std::ios::ate);
					}
					if (!file) return;
					const auto length = file.tellg();
					if (length < 8 || static_cast<std::uint64_t>(length) > std::numeric_limits<std::uint32_t>::max()) return;
					data.resize(static_cast<std::size_t>(length));
					file.seekg(0);
					ok = static_cast<bool>(file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size())));
					std::error_code error;
					auto absolute = std::filesystem::absolute(path, error);
					if (!error) path = std::move(absolute);
				}

				template <typename T> T Read() {
					if constexpr (std::is_floating_point_v<T>) {
						const std::uint32_t bits = Read<std::uint32_t>();
						T value;
						std::memcpy(&value, &bits, sizeof(value));
						if (std::isfinite(value)) return value;
						ok = false;
						return T{};
					}
					else {
						if (!ok || sizeof(T) > data.size() - offset) { ok = false; return T{}; }
						using Unsigned = std::make_unsigned_t<T>;
						Unsigned value = 0;
						for (std::size_t index = 0; index < sizeof(T); ++index) value |= static_cast<Unsigned>(data[offset++]) << (index * 8);
						return static_cast<T>(value);
					}
				}

				std::uint32_t Count(std::size_t itemSize) {
					const auto count = Read<std::uint32_t>();
					if (!itemSize || count <= (data.size() - offset) / itemSize) return count;
					ok = false;
					return 0;
				}

				std::string String() {
					const auto size = Count(1);
					std::string value(reinterpret_cast<const char*>(data.data() + offset), size);
					offset += size;
					return value;
				}

				bool Signature(char kind) { return Read<std::uint8_t>() == 'S' && Read<std::uint8_t>() == '3' && Read<std::uint8_t>() == kind && Read<std::uint8_t>() == 0; }
				Vector3 Vector() { return {Read<float>(), Read<float>(), Read<float>()}; }
				Transform TransformValue() { return {Vector(), Vector(), Vector()}; }
				const std::filesystem::path& FilePath() const { return path; }
				std::size_t Remaining() const { return data.size() - offset; }
				bool Finished() const { return ok && offset == data.size(); }
		};

		bool ReadS3DModel(S3DReader& reader, S3DRecord& record) {
			record.data.vertices.resize(reader.Count(48));
			record.data.indices.resize(reader.Count(4));
			record.sections.resize(reader.Count(12));
			record.materials.resize(reader.Count(1));
			record.bones.resize(reader.Count(1));
			for (auto& vertex : record.data.vertices) {
				vertex.position = reader.Vector();
				vertex.normal = reader.Vector();
				vertex.uv[0] = reader.Read<float>();
				vertex.uv[1] = reader.Read<float>();
				for (float& color : vertex.color) color = reader.Read<float>();
			}
			for (auto& index : record.data.indices) index = reader.Read<std::uint32_t>();
			for (auto& section : record.sections) section = {reader.Read<std::uint32_t>(), reader.Read<std::uint32_t>(), reader.Read<std::uint32_t>()};
			for (auto& material : record.materials) {
				material.baseColor = reader.Vector();
				material.roughness = reader.Read<float>(); material.metallic = reader.Read<float>(); material.normalScale = reader.Read<float>(); material.aoStrength = reader.Read<float>(); material.displacementScale = reader.Read<float>();
				for (float& value : material.uvScale) value = reader.Read<float>();
				for (float& value : material.uvOffset) value = reader.Read<float>();
				material.flipNormalY = reader.Read<std::uint8_t>() != 0; material.transparent = reader.Read<std::uint8_t>() != 0; material.unlit = reader.Read<std::uint8_t>() != 0;
				material.opacity = reader.Read<float>();
				material.emissive = reader.Vector();
				for (const auto path : materialTexturePaths) material.*path = reader.String();
				material.opacityTexturePath = reader.String();
				material.vertexModifierSource = reader.String();
			}
			for (auto& bone : record.bones) {
				bone.name = reader.String();
				bone.parentIndex = reader.Read<std::int32_t>(); bone.bindTransform = reader.TransformValue();
			}
			record.data.skinWeights.resize(reader.Count(16));
			for (auto& skin : record.data.skinWeights) {
				for (auto& index : skin.boneIndices) index = reader.Read<std::uint16_t>();
				for (auto& weight : skin.weights) weight = reader.Read<std::uint16_t>();
			}
			if (!reader.ok || !record.data.Validate() || !Mesh::ValidateSections(record.data.indices.size(), record.materials.size(), record.sections)) return false;
			if (record.bones.empty()) return record.data.skinWeights.empty();
			Skeleton skeleton;
			skeleton.bones = std::move(record.bones);
			const bool valid = skeleton.Validate() && Detail::ValidateSkeletonIndices(record.data, skeleton);
			record.bones = std::move(skeleton.bones);
			return valid;
		}

		bool ReadS3D(const std::string& fileName, std::filesystem::path& filePath, std::unordered_map<std::string, S3DRecord>& models, std::unordered_map<std::string, MeshData>& colliders, std::vector<S3DRecord>& records) {
			S3DReader reader(fileName);
			filePath = reader.FilePath();
			if (!reader.Signature('D')) return false;
			const auto modelCount = reader.Count(1);
			models.reserve(modelCount);
			for (std::uint32_t modelIndex = 0; modelIndex < modelCount; ++modelIndex) {
				S3DRecord model{};
				model.name = reader.String();
				std::string name = model.name;
				if (!ReadS3DModel(reader, model) || !models.emplace(std::move(name), std::move(model)).second) return false;
			}
			const auto objectCount = reader.Count(1);
			if (!objectCount) return false;
			records.reserve(objectCount);
			std::unordered_set<std::string> names;
			std::unordered_set<std::string> parents;
			for (std::uint32_t objectIndex = 0; objectIndex < objectCount && reader.ok; ++objectIndex) {
				S3DRecord record{};
				record.name = reader.String();
				record.type = reader.Read<std::uint8_t>();
				const auto parameterCount = reader.Count(8);
				if (!names.insert(record.name).second || !parameterCount) return false;
				record.parameters.reserve(parameterCount);
				std::unordered_set<std::string> keys;
				for (std::uint32_t parameterIndex = 0; parameterIndex < parameterCount; ++parameterIndex) {
					std::string key = reader.String();
					std::string value = reader.String();
					if (!keys.insert(key).second || (parameterIndex && (key == "isParent" || key == "parent"))) return false;
					record.parameters.emplace_back(std::move(key), std::move(value));
				}
				const auto& hierarchy = record.parameters.front();
				if (hierarchy.first == "isParent") {
					if (hierarchy.second != "True" && hierarchy.second != "False") return false;
					if (hierarchy.second == "True") parents.insert(record.name);
				}
				else if (hierarchy.first != "parent" || !parents.count(hierarchy.second)) return false;
				record.transform = reader.TransformValue();
				if (record.type == 0) {
					record.source = reader.String();
					if (!models.count(record.source)) return false;
					const auto collider = std::find_if(record.parameters.begin(), record.parameters.end(), [](const auto& parameter) { return parameter.first == "collider"; });
					if (collider != record.parameters.end()) {
						record.parameters.erase(collider);
						MeshData data;
						data.vertices.resize(reader.Count(12));
						for (auto& vertex : data.vertices) vertex.position = reader.Vector();
						data.indices.resize(reader.Count(4));
						for (auto& index : data.indices) index = reader.Read<std::uint32_t>();
						if (!reader.ok) return false;
						if (!data.indices.empty() && data.indices.size() % 3 == 0 && data.Validate()) colliders.emplace(record.source, std::move(data));
					}
				}
				else if (record.type == 1) {
					const auto type = reader.Read<std::uint8_t>();
					if (type > 2) return false;
					record.light.type = static_cast<Light::Type>(type);
					record.light.color = reader.Vector();
					record.light.intensity = reader.Read<float>(); record.light.range = reader.Read<float>(); record.light.innerSpotAngle = reader.Read<float>(); record.light.outerSpotAngle = reader.Read<float>();
					record.light.castShadows = reader.Read<std::uint8_t>() != 0;
					record.light.radius = reader.Read<float>();
				}
				else if (record.type == 2) {
					record.probeDistance = reader.Read<float>();
				}
				else return false;
				records.push_back(std::move(record));
			}
			return reader.Finished();
		}
	}

	AnimationClip* Animator::Load(const std::string& path) {
		if (auto found = clips.find(path); found != clips.end()) return &found->second;
		S3DReader reader(path);
		AnimationClip clip;
		const bool signature = reader.Signature('A');
		clip.boneCount = reader.Read<std::uint32_t>();
		clip.frameCount = reader.Read<std::uint32_t>();
		clip.sampleRate = reader.Read<float>();
		if (!signature || !reader.ok || !clip.boneCount || !clip.frameCount || clip.sampleRate <= 0.0f || static_cast<std::uint64_t>(clip.boneCount) * clip.frameCount != reader.Remaining() / 40 || reader.Remaining() % 40) {
			SDL_Log("Could not load animation %s", path.c_str());
			return nullptr;
		}
		clip.samples.resize(static_cast<std::size_t>(clip.boneCount) * clip.frameCount);
		for (auto& sample : clip.samples) {
			sample.position = reader.Vector();
			sample.rotation = Math::NormalizeQuaternion({reader.Read<float>(), reader.Read<float>(), reader.Read<float>(), reader.Read<float>()});
			sample.scale = reader.Vector();
		}
		if (!reader.ok) {
			SDL_Log("Could not load animation %s", path.c_str());
			return nullptr;
		}
		return &clips.emplace(path, std::move(clip)).first->second;
	}

	bool Animator::Start(const std::string& path, bool loop, float duration) {
		Skeleton* skeleton = owner ? owner->GetComponent<Skeleton>() : nullptr;
		if (!skeleton) { SDL_Log("Animator requires a skeleton on the same object"); return false; }
		AnimationClip* clip = Load(path);
		if (!clip || clip->boneCount != skeleton->bones.size()) { if (clip) SDL_Log("Animation bone count does not match skeleton: %s", path.c_str()); return false; }
		if (loop && looping && currentPath == path) return true;
		const float length = std::isfinite(duration) && duration >= 0.0f ? duration : std::max(0.0f, std::isfinite(blendDuration) ? blendDuration : 0.0f);
		const bool blending = blendLength > 0.0f && blendTime < blendLength;
		if (blending && previousClip == clip && previousPath == path && previousLooping == loop) {
			std::swap(currentClip, previousClip);
			std::swap(currentPath, previousPath);
			std::swap(time, previousTime);
			std::swap(looping, previousLooping);
			blendTime = length * (1.0f - blendTime / blendLength);
			blendLength = length;
			return true;
		}
		blendFrom.clear();
		if (blending || !currentClip) {
			for (std::size_t index = 0; index < skeleton->bones.size(); ++index) {
				const auto& bone = skeleton->bones[index];
				blendFrom.push_back(basePoses.size() == skeleton->bones.size() ? basePoses[index] : bone.animated ? bone.animatedPose : BonePose{bone.poseTransform.position, Math::Quaternion(bone.poseTransform.rotation), bone.poseTransform.scale});
			}
			previousClip = nullptr;
			previousPath.clear();
		}
		else {
			previousClip = currentClip;
			previousPath = currentPath;
			previousTime = time;
			previousLooping = looping;
		}
		const double previousDuration = previousClip ? Duration(*previousClip) : 0.0;
		time = loop && previousClip && previousLooping && previousDuration > 0.0 ? previousTime / previousDuration * Duration(*clip) : 0.0;
		currentPath = path;
		currentClip = clip;
		looping = loop;
		blendTime = 0.0f;
		blendLength = length;
		return true;
	}

	bool Animator::Default(const std::string& path) {
		if (!Start(path, true, -1.0f)) return false;
		defaultPath = path;
		return true;
	}

	bool Animator::PlayAnimation(const std::string& path, float duration) { return Start(path, false, duration); }
	bool Animator::PlayAnimation(const std::string& path, const std::string& rootBone, float weight, const std::vector<std::string>& excludedBones) {
		auto* skeleton = owner ? owner->GetComponent<Skeleton>() : nullptr;
		if (!skeleton || (!rootBone.empty() && skeleton->FindBone(rootBone) < 0)) return false;
		for (const auto& name : excludedBones) if (skeleton->FindBone(name) < 0) return false;
		auto* clip = Load(path);
		if (!clip || clip->boneCount != skeleton->bones.size()) return false;
		layerPreviousClip = !layerPath.empty() && layerClip && layerMask.size() == skeleton->bones.size() ? layerClip : nullptr;
		if (layerPreviousClip) {
			const float fade = layerFading && layerFadeDuration > 0.0f ? std::clamp(1.0f - layerFadeTime / layerFadeDuration, 0.0f, 1.0f) : 1.0f;
			layerPreviousMask = layerMask;
			for (auto& value : layerPreviousMask) value *= fade;
			layerPreviousTime = layerTime;
		}
		layerPath = path;
		layerClip = clip;
		layerTime = 0.0;
		layerBlendTime = 0.0f;
		layerFading = false;
		layerMask.assign(skeleton->bones.size(), 0.0f);
		layerRoot.clear();
		layerWeight = -1.0f;
		SetAnimationMask(rootBone, weight, excludedBones);
		layerMask = maskTarget;
		maskFrom = maskTarget;
		return true;
	}
	bool Animator::SetAnimationMask(const std::string& rootBone, float weight, const std::vector<std::string>& excludedBones) {
		auto* skeleton = owner ? owner->GetComponent<Skeleton>() : nullptr;
		if (!skeleton || layerPath.empty()) return false;
		const int root = rootBone.empty() ? -1 : skeleton->FindBone(rootBone);
		if (!rootBone.empty() && root < 0) return false;
		resolvedExcluded.clear();
		for (const auto& name : excludedBones) {
			const int index = skeleton->FindBone(name);
			if (index < 0) return false;
			resolvedExcluded.push_back(index);
		}
		skeleton->EnsureTopology();
		weight = std::isfinite(weight) ? std::clamp(weight, 0.0f, 1.0f) : 0.0f;
		if (layerRoot == rootBone && layerWeight == weight && layerExcludedBones == excludedBones && maskTarget.size() == skeleton->bones.size() && maskSkeleton == skeleton && maskTopologyVersion == skeleton->topologyVersion && maskRootIndex == root && maskExcludedIndices == resolvedExcluded) return true;
		maskFrom = layerMask;
		maskTarget.assign(skeleton->bones.size(), 0.0f);
		maskIncluded.assign(skeleton->bones.size(), 0);
		maskBlocked.assign(skeleton->bones.size(), 0);
		for (const int index : resolvedExcluded) maskBlocked[index] = 1;
		for (const auto index : skeleton->parentFirst) {
			const int parent = skeleton->bones[index].parentIndex;
			maskIncluded[index] = root < 0 || static_cast<int>(index) == root || (parent >= 0 && maskIncluded[parent]);
			maskBlocked[index] = maskBlocked[index] || (parent >= 0 && maskBlocked[parent]);
			if (maskIncluded[index] && !maskBlocked[index]) maskTarget[index] = weight;
		}
		maskSkeleton = skeleton;
		maskTopologyVersion = skeleton->topologyVersion;
		maskRootIndex = root;
		maskExcludedIndices = resolvedExcluded;
		layerRoot = rootBone;
		layerExcludedBones = excludedBones;
		layerWeight = weight;
		maskBlendTime = 0.0f;
		return true;
	}
	void Animator::StopAnimationLayer(float duration) {
		if (layerPath.empty()) return;
		layerFadeDuration = std::isfinite(duration) && duration >= 0.0f ? duration : std::max(0.0f, std::isfinite(blendDuration) ? blendDuration : 0.0f);
		if (layerFadeDuration == 0.0f) {
			if (owner) if (auto* skeleton = owner->GetComponent<Skeleton>(); skeleton && basePoses.size() == skeleton->bones.size()) {
				for (std::size_t index = 0; index < skeleton->bones.size(); ++index) {
					skeleton->bones[index].animatedPose = basePoses[index];
					skeleton->bones[index].animated = true;
				}
				skeleton->MarkPoseDirty();
			}
			layerPath.clear(); layerClip = nullptr;
			return;
		}
		layerFading = true;
		layerFadeTime = 0.0f;
	}
	bool Animator::LoopAnimation(const std::string& path, float duration) { return Start(path, true, duration); }
	void Animator::StopAnimation() { if (!defaultPath.empty()) Start(defaultPath, true, -1.0f); else ClearBase(); }
	void Animator::ClearBase() {
		currentPath.clear();
		currentClip = nullptr;
		previousClip = nullptr;
		previousPath.clear();
		blendFrom.clear();
	}

	void Animator::UpdateBase(float deltaTime) {
		if (currentPath.empty() || !owner) return;
		Skeleton* skeleton = owner->GetComponent<Skeleton>();
		if (!skeleton || !currentClip || currentClip->boneCount != skeleton->bones.size()) return;
		const AnimationClip& clip = *currentClip;
		const double duration = Duration(clip);
		const double playbackSpeed = std::isfinite(speed) ? std::max(0.0f, speed) : 1.0;
		const float dt = std::isfinite(deltaTime) ? std::max(0.0f, deltaTime) : 0.0f;
		const double step = dt * playbackSpeed;
		const bool finished = !looping && time + step >= duration;
		const double used = finished && !defaultPath.empty() ? std::max(0.0, duration - time) : step;
		const float elapsed = playbackSpeed > 0.0 && used < step ? static_cast<float>(used / playbackSpeed) : dt;
		time = Advance(clip, time, used, looping);
		blendTime += elapsed;
		const float blend = blendLength > 0.0f ? std::clamp(blendTime / blendLength, 0.0f, 1.0f) : 1.0f;
		if (previousClip && previousClip->boneCount != skeleton->bones.size()) previousClip = nullptr;
		if (previousClip) previousTime = Advance(*previousClip, previousTime, used, previousLooping);
		const bool fromClip = blend < 1.0f && previousClip;
		const bool fromPose = blend < 1.0f && !previousClip && blendFrom.size() == skeleton->bones.size();
		for (std::size_t index = 0; index < skeleton->bones.size(); ++index) {
			BonePose pose = SamplePose(clip, time, index);
			if (fromClip) pose = Math::InterpolatePose(SamplePose(*previousClip, previousTime, index), pose, blend);
			else if (fromPose) pose = Math::InterpolatePose(blendFrom[index], pose, blend);
			skeleton->bones[index].animatedPose = pose;
			skeleton->bones[index].animated = true;
		}
		skeleton->MarkPoseDirty();
		if (blend >= 1.0f) {
			previousClip = nullptr;
			previousPath.clear();
			blendFrom.clear();
		}
		if (finished) {
			if (!defaultPath.empty()) {
				if (Start(defaultPath, true, -1.0f)) UpdateBase(dt - elapsed);
				else ClearBase();
			}
			else if (blend >= 1.0f) ClearBase();
		}
	}

	void Animator::Update(float deltaTime) {
		if (!layerPath.empty() && owner) if (auto* skeleton = owner->GetComponent<Skeleton>(); skeleton && basePoses.size() == skeleton->bones.size()) {
			for (std::size_t index = 0; index < skeleton->bones.size(); ++index) {
				skeleton->bones[index].animatedPose = basePoses[index];
				skeleton->bones[index].animated = true;
			}
			skeleton->MarkPoseDirty();
		}
		UpdateBase(deltaTime);
		auto* skeleton = owner ? owner->GetComponent<Skeleton>() : nullptr;
		if (!skeleton) return;
		basePoses.clear();
		for (const auto& bone : skeleton->bones) basePoses.push_back(bone.animated ? bone.animatedPose : BonePose{bone.poseTransform.position, Math::Quaternion(bone.poseTransform.rotation), bone.poseTransform.scale});
		if (layerPath.empty()) return;
		if (!layerClip || layerClip->boneCount != skeleton->bones.size() || layerMask.size() != skeleton->bones.size()) { layerPath.clear(); layerClip = nullptr; return; }
		const auto& clip = *layerClip;
		const float dt = std::isfinite(deltaTime) ? std::max(0.0f, deltaTime) : 0.0f;
		const float playback = std::isfinite(layerSpeed) ? std::max(0.0f, layerSpeed) : 1.0f;
		const double duration = Duration(clip);
		if (!layerFading) layerTime = std::min(duration, layerTime + dt * playback);
		layerBlendTime += dt;
		const float transition = std::isfinite(blendDuration) ? std::max(0.0f, blendDuration) : 0.0f;
		maskBlendTime += dt;
		const float maskBlend = transition > 0.0f ? std::clamp(maskBlendTime / transition, 0.0f, 1.0f) : 1.0f;
		const float blend = transition > 0.0f ? std::clamp(layerBlendTime / transition, 0.0f, 1.0f) : 1.0f;
		if (layerFading) layerFadeTime += dt;
		const float fade = layerFading ? std::clamp(1.0f - layerFadeTime / layerFadeDuration, 0.0f, 1.0f) : 1.0f;
		if (layerPreviousClip && (layerPreviousClip->boneCount != skeleton->bones.size() || layerPreviousMask.size() != skeleton->bones.size() || blend >= 1.0f)) layerPreviousClip = nullptr;
		if (layerPreviousClip) layerPreviousTime = Advance(*layerPreviousClip, layerPreviousTime, dt * playback, false);
		for (std::size_t index = 0; index < skeleton->bones.size(); ++index) {
			layerMask[index] = maskFrom[index] + (maskTarget[index] - maskFrom[index]) * maskBlend;
			const float weight = layerMask[index] * fade * (layerPreviousClip ? 1.0f : blend);
			BonePose pose = weight == 0.0f ? basePoses[index] : Math::InterpolatePose(basePoses[index], SamplePose(clip, layerTime, index), weight);
			if (layerPreviousClip) {
				const float previousWeight = layerPreviousMask[index];
				const BonePose previous = previousWeight == 0.0f ? basePoses[index] : Math::InterpolatePose(basePoses[index], SamplePose(*layerPreviousClip, layerPreviousTime, index), previousWeight);
				pose = Math::InterpolatePose(previous, pose, blend);
			}
			skeleton->bones[index].animatedPose = pose;
			skeleton->bones[index].animated = true;
		}
		skeleton->MarkPoseDirty();
		if (layerFading && fade <= 0.0f) { layerPath.clear(); layerClip = nullptr; }
		else if (!layerFading && layerTime >= duration) StopAnimationLayer();
	}

	namespace Physics {
		void EnsureMeshCollider(Object& object);
		void SetMeshCollider(Object& object, const MeshData& data);
	}

	bool Object::LoadS3D(const std::string& fileName) {
		std::filesystem::path sourcePath;
		std::vector<S3DRecord> records;
		std::unordered_map<std::string, S3DRecord> models;
		std::unordered_map<std::string, MeshData> colliders;
		if (!ReadS3D(fileName, sourcePath, models, colliders, records) || (records.size() > 1 && !scene)) {
			SDL_Log("Could not load %s", fileName.c_str());
			return false;
		}
		const auto parentPath = sourcePath.parent_path();
		for (auto& [name, model] : models) for (auto& material : model.materials) {
			for (const auto path : materialTexturePaths) {
				auto& value = material.*path;
				if (!value.empty() && std::filesystem::path(value).is_relative()) value = (parentPath / value).lexically_normal().string();
			}
			if (!material.opacityTexturePath.empty() && std::filesystem::path(material.opacityTexturePath).is_relative()) material.opacityTexturePath = (parentPath / material.opacityTexturePath).lexically_normal().string();
		}
		std::unordered_map<std::string, std::size_t> remainingReferences;
		for (const auto& record : records) if (record.type == 0) ++remainingReferences[record.source];
		std::unordered_map<std::string, Object*> created;
		created.reserve(records.size());
		for (std::size_t index = 0; index < records.size(); ++index) {
			auto& record = records[index];
			Object* object = index ? &scene->CreateObject<>(record.name) : this;
			object->name = record.name;
			object->transform.importedScale = {1.0f, 1.0f, 1.0f};
			const auto& hierarchy = record.parameters.front();
			Object* parent = hierarchy.first == "parent" ? created.at(hierarchy.second) : nullptr;
			object->SetParent(parent, false);
			if (parent) {
				object->transform.localPosition = record.transform.position;
				object->transform.localRotation = record.transform.rotation;
				object->transform.localScale = record.transform.scale;
			}
			else {
				object->transform.position = record.transform.position;
				object->transform.rotation = record.transform.rotation;
				object->transform.scale = record.transform.scale;
			}
			object->UpdateWorldTransform();
			for (const auto& [key, value] : record.parameters) object->SetProperty<std::string>(key, value);
			auto loadBoolean = [&](const char* property, bool fallback) {
				bool result = fallback;
				for (const auto& [key, value] : record.parameters) {
					if (key != property) continue;
					std::string normalized = value;
					for (char& character : normalized) if (character >= 'A' && character <= 'Z') character += 'a' - 'A';
					if (normalized == "true" || normalized == "1") result = true;
					else if (normalized == "false" || normalized == "0") result = false;
				}
				return result;
			};
			if (record.type == 0) object->renderStatic = loadBoolean("renderStatic", true);
			for (const auto& [key, value] : record.parameters) {
				if (key != "mapResolution") continue;
				int resolution = 0;
				const auto parsed = std::from_chars(value.data(), value.data() + value.size(), resolution);
				if (parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() && resolution >= 0) object->mapResolution = resolution;
			}
			if (record.type == 0) {
				auto& model = models.at(record.source);
				const bool lastReference = --remainingReferences.at(record.source) == 0;
				Mesh* mesh = object->GetComponent<Mesh>();
				if (!mesh) mesh = &object->AddComponent<Mesh>();
				if (lastReference) mesh->data = std::move(model.data);
				else mesh->data = model.data;
				mesh->material = Material{};
				if (lastReference) mesh->materials = std::move(model.materials);
				else mesh->materials = model.materials;
				if (lastReference) mesh->sections = std::move(model.sections);
				else mesh->sections = model.sections;
				mesh->MarkDirty();
				if (const auto found = colliders.find(record.source); found != colliders.end()) Physics::SetMeshCollider(*object, found->second);
				else Physics::EnsureMeshCollider(*object);
				if (!model.bones.empty()) {
					Skeleton* skeleton = object->GetComponent<Skeleton>();
					if (!skeleton) skeleton = &object->AddComponent<Skeleton>();
					if (lastReference) skeleton->bones = std::move(model.bones);
					else skeleton->bones = model.bones;
					skeleton->InitializePose();
				}
			}
			else if (record.type == 1) {
				Light* light = object->GetComponent<Light>();
				if (!light) light = &object->AddComponent<Light>();
				*light = record.light;
				light->owner = object;
				light->renderStatic = loadBoolean("renderStatic", true);
				light->castShadows = loadBoolean("castShadows", light->castShadows);
			}
			else if (std::isfinite(record.probeDistance) && record.probeDistance > 0.0f) {
				ReflectionProbe* probe = object->GetComponent<ReflectionProbe>();
				if (!probe) probe = &object->AddComponent<ReflectionProbe>();
				const float diameter = record.probeDistance * 2.0f;
				probe->size = {std::abs(record.transform.scale.x) * diameter, std::abs(record.transform.scale.y) * diameter, std::abs(record.transform.scale.z) * diameter};
			}
			created.emplace(record.name, object);
		}
		for (const auto& [name, object] : created) {
			object->transform.importedScale = object->transform.scale;
			object->transform.scale = {1.0f, 1.0f, 1.0f};
			object->transform.localScale = {1.0f, 1.0f, 1.0f};
		}
		for (const auto& [name, object] : created) {
			if (object->parent) {
				Vector3 axes[3];
				Math::GetRotationAxes(object->parent->transform.rotation, axes);
				const auto offset = Math::Subtract(object->transform.position, object->parent->transform.position);
				object->transform.localPosition = {Math::Dot(offset, axes[0]), Math::Dot(offset, axes[1]), Math::Dot(offset, axes[2])};
			}
			else object->transform.localPosition = object->transform.position;
		}
		return true;
	}
}
