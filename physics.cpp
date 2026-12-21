#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace Sapphire {

	class PhysicsBody : public Component {
		public:
			Vector3 velocity;
			Vector3 previousPosition;
			bool useGravity = true;
			bool grounded = false;
			float slopeLimit = 45.0f;
			float stepHeight = 0.3f;
			float SlopeCosine() const {
				if (cachedSlope != slopeLimit) {
					cachedSlope = slopeLimit;
					cachedCosine = std::cos(slopeLimit * Math::degreesToRadians);
				}
				return cachedCosine;
			}

		private:
			mutable float cachedSlope = std::numeric_limits<float>::quiet_NaN();
			mutable float cachedCosine = 0.0f;
	};

	class Collider : public Component {
		public:
			std::variant<std::monostate, Primitive, MeshData> mesh;
			Vector3 localPosition;
			Vector3 localRotation;
			Vector3 size{};
	};
	namespace Physics {
		struct RaycastHit {
			Object* object = nullptr;
			Collider* collider = nullptr;
			Vector3 point;
			Vector3 normal;
			float distance = 0.0f;
		};

		void EnsureMeshCollider(Object& object) {
			if (!object.GetComponent<Collider>()) object.AddComponent<Collider>();
		}

		void SetMeshCollider(Object& object, const MeshData& data) {
			Collider* collider = object.GetComponent<Collider>();
			if (!collider) collider = &object.AddComponent<Collider>();
			collider->mesh = data;
		}

		namespace {
			using namespace Math;

			constexpr float skinWidth = 0.005f;
			constexpr float floorProbeDistance = 0.05f;
			constexpr float axisEpsilon = 0.000001f;
			constexpr int maxMoveIterations = 5;
			constexpr int maxOverlapIterations = 5;
			constexpr std::size_t trianglesPerLeaf = 8;

			struct Box {
				Vector3 center;
				Vector3 axes[3];
				float halfSize[3];
			};

			struct Capsule {
				Vector3 start;
				Vector3 end;
				float radius;
			};

			struct Triangle {
				std::uint32_t indices[3];
			};

			struct BvhNode {
				Bounds bounds;
				std::uint32_t first = 0;
				std::uint32_t count = 0;
				int left = -1;
				int right = -1;
			};


			struct MeshBounds {
				Bounds bounds;
				MeshRevision revision;
				std::uint64_t generation = 0;
			};

			struct MeshTree {
				MeshRevision revision;
				std::uint64_t signature = 0;
				bool ownerSource = false;
				std::uint64_t generation = 0;
				std::uint64_t checkedGeneration = 0;
				std::vector<Triangle> triangles;
				std::vector<std::uint32_t> order;
				std::vector<BvhNode> nodes;
				float winding = 1.0f;
				bool closed = false;
				bool debugReady = false;
				std::vector<std::pair<std::uint32_t, std::uint32_t>> debugEdges;
				std::vector<Vector3> debugPositions;
				std::vector<std::uint8_t> debugPositionReady;
			};

			struct Contact {
				float time = 1.0f;
				float penetration = 0.0f;
				Vector3 normal;
				Vector3 surfaceNormal;
				Vector3 point;
				bool hit = false;
			};

			struct EarlierContact {
				bool operator()(const Contact& candidate, const Contact& current) const { return !current.hit || candidate.time < current.time; }
			};

			std::unordered_map<const Mesh*, MeshBounds> meshBounds;
			std::uint64_t cacheGeneration = 0;
			std::unordered_map<const MeshData*, MeshTree> meshTrees;
			enum class CollisionType { None, Cube, Capsule, Mesh };

			struct ColliderRecord {
				Object* object;
				Collider* collider;
				PhysicsBody* body;
				Box box;
				Capsule capsule;
				Bounds bounds;
				Vector3 axes[3]{};
				CollisionType type = CollisionType::None;
				const MeshData* data = nullptr;
				Transform transform;
				Mesh* ownerMesh = nullptr;
				MeshTree* tree = nullptr;
				bool liveTransform = false;
			};
			std::vector<ColliderRecord> colliderRecords;
			std::vector<std::size_t> staticTargets, dynamicPrimitives, bodyTargets, largeTargets;
			std::unordered_map<std::uint64_t, std::vector<std::size_t>> staticGrid;
			std::vector<std::uint32_t> queryVisits;
			std::uint32_t queryStamp = 0;
			bool collidersStale = true;
			constexpr float gridCellSize = 16.0f;
			constexpr std::int64_t gridCellLimit = 64;
			MeshTree& GetTree(const MeshData& data, const Mesh* ownerMesh);
			const MeshData& BuiltinPlane() { static const MeshData plane = Primitive::Plane.Mesh(); return plane; }
			Bounds DataBounds(const MeshData& data);
			struct BodyRecord {
				Object* object;
				PhysicsBody* body;
				Collider* collider;
			};
			std::vector<BodyRecord> bodyRecords;
			std::vector<Vector3> retainedDebugLines;

			const Bounds& GetMeshBounds(const Mesh& mesh) {
				auto [entry, inserted] = meshBounds.try_emplace(&mesh);
				if (inserted || !entry->second.revision.Matches(mesh)) {
					entry->second.bounds = DataBounds(mesh.data);
					entry->second.revision.Set(mesh);
				}
				entry->second.generation = cacheGeneration;
				return entry->second.bounds;
			}

			const MeshData* CollisionMesh(Object& object, const Collider& collider) {
				if (const auto* primitive = std::get_if<Primitive>(&collider.mesh)) {
					if (primitive->shape != Primitive::Shape::Plane) return nullptr;
					return &BuiltinPlane();
				}
				if (const auto* data = std::get_if<MeshData>(&collider.mesh)) return data;
				if (auto* mesh = object.GetComponent<Mesh>()) return &mesh->data;
				return nullptr;
			}

			CollisionType ColliderType(Object& object, const Collider& collider) {
				if (const auto* primitive = std::get_if<Primitive>(&collider.mesh)) {
					if (primitive->shape == Primitive::Shape::Cube) return CollisionType::Cube;
					if (primitive->shape == Primitive::Shape::Capsule) return CollisionType::Capsule;
					return CollisionType::Mesh;
				}
				const MeshData* data = CollisionMesh(object, collider);
				return data && !data->vertices.empty() ? CollisionType::Mesh : CollisionType::None;
			}

			Bounds DataBounds(const MeshData& data) {
				Bounds bounds = EmptyBounds();
				for (const auto& vertex : data.vertices) Include(bounds, vertex.position);
				return bounds;
			}

			Vector3 ColliderSize(Object& object, const Collider& collider, const MeshData* source = nullptr, const Bounds* sourceBounds = nullptr) {
				if (collider.size.x > 0.0f && collider.size.y > 0.0f && collider.size.z > 0.0f) return collider.size;
				const Mesh* ownerMesh = object.GetComponent<Mesh>();
				const MeshData* reference = std::holds_alternative<MeshData>(collider.mesh) || !ownerMesh || ownerMesh->data.vertices.empty() ? source : &ownerMesh->data;
				Vector3 dimensions{1.0f, 1.0f, 1.0f};
				if (reference && !reference->vertices.empty()) {
					const Bounds bounds = sourceBounds && reference == source ? *sourceBounds : ownerMesh && reference == &ownerMesh->data ? GetMeshBounds(*ownerMesh) : DataBounds(*reference);
					dimensions = Subtract(bounds.maximum, bounds.minimum);
				}
				const Vector3 scale = TransformAccess::Scale(object.transform);
				return {collider.size.x > 0.0f ? collider.size.x : dimensions.x * std::abs(scale.x), collider.size.y > 0.0f ? collider.size.y : dimensions.y * std::abs(scale.y), collider.size.z > 0.0f ? collider.size.z : dimensions.z * std::abs(scale.z)};
			}

			Transform ColliderPose(Object& object, const Collider& collider, const Vector3* preparedAxes = nullptr) {
				Transform pose = object.transform;
				Vector3 axes[3];
				if (preparedAxes) std::copy_n(preparedAxes, 3, axes);
				else GetAxes(object.transform, axes);
				const auto scale = TransformAccess::Scale(object.transform);
				const Vector3 offset{collider.localPosition.x * scale.x, collider.localPosition.y * scale.y, collider.localPosition.z * scale.z};
				pose.position = Add(object.transform.position, Add(Add(Scale(axes[0], offset.x), Scale(axes[1], offset.y)), Scale(axes[2], offset.z)));
				pose.rotation = ComposeRotation(object.transform.rotation, collider.localRotation, axes);
				return pose;
			}

			Transform CollisionMeshTransform(Object& object, const Collider& collider, const MeshData& data, const Bounds* preparedBounds = nullptr, const Vector3* preparedAxes = nullptr) {
				Transform pose = ColliderPose(object, collider, preparedAxes);
				const Mesh* ownerMesh = object.GetComponent<Mesh>();
				const Bounds bounds = preparedBounds ? *preparedBounds : ownerMesh && &ownerMesh->data == &data ? GetMeshBounds(*ownerMesh) : DataBounds(data);
				const Vector3 sourceSize = Subtract(bounds.maximum, bounds.minimum);
				const Vector3 targetSize = ColliderSize(object, collider, &data, preparedBounds ? &bounds : nullptr);
				const Vector3 ownerScale = TransformAccess::Scale(object.transform);
				TransformAccess::SetScale(pose, {sourceSize.x > 0.0f ? std::copysign(targetSize.x / sourceSize.x, ownerScale.x) : ownerScale.x, sourceSize.y > 0.0f ? std::copysign(targetSize.y / sourceSize.y, ownerScale.y) : ownerScale.y, sourceSize.z > 0.0f ? std::copysign(targetSize.z / sourceSize.z, ownerScale.z) : ownerScale.z});
				return pose;
			}

			Box WorldBox(Object& object, const Collider& collider) {
				const Transform transform = ColliderPose(object, collider);
				Box box;
				GetAxes(transform, box.axes);
				const Vector3 size = ColliderSize(object, collider, CollisionMesh(object, collider));
				box.center = transform.position;
				box.halfSize[0] = size.x * 0.5f;
				box.halfSize[1] = size.y * 0.5f;
				box.halfSize[2] = size.z * 0.5f;
				return box;
			}

			Capsule CapsuleFromPose(const Transform& transform, const Vector3& size) {
				Vector3 axes[3];
				GetAxes(transform, axes);
				const float height = size.z;
				const float radius = Primitive::CapsuleRadius(size);
				const Vector3 segment = Scale(axes[2], std::max(0.0f, height * 0.5f - radius));
				Vector3 start = Subtract(transform.position, segment), end = Add(transform.position, segment);
				if (start.z > end.z) std::swap(start, end);
				return {start, end, radius};
			}

			Capsule WorldCapsule(Object& object, const Collider& collider) { return CapsuleFromPose(ColliderPose(object, collider), ColliderSize(object, collider)); }

			Bounds BoxBounds(const Box& box) {
				const Vector3 extent{box.halfSize[0] * std::abs(box.axes[0].x) + box.halfSize[1] * std::abs(box.axes[1].x) + box.halfSize[2] * std::abs(box.axes[2].x), box.halfSize[0] * std::abs(box.axes[0].y) + box.halfSize[1] * std::abs(box.axes[1].y) + box.halfSize[2] * std::abs(box.axes[2].y), box.halfSize[0] * std::abs(box.axes[0].z) + box.halfSize[1] * std::abs(box.axes[1].z) + box.halfSize[2] * std::abs(box.axes[2].z)};
				return {{box.center.x - extent.x, box.center.y - extent.y, box.center.z - extent.z}, {box.center.x + extent.x, box.center.y + extent.y, box.center.z + extent.z}};
			}

			Bounds CapsuleBounds(const Capsule& capsule) {
				const Vector3 extent{capsule.radius, capsule.radius, capsule.radius};
				return {{std::min(capsule.start.x, capsule.end.x) - extent.x, std::min(capsule.start.y, capsule.end.y) - extent.y, std::min(capsule.start.z, capsule.end.z) - extent.z}, {std::max(capsule.start.x, capsule.end.x) + extent.x, std::max(capsule.start.y, capsule.end.y) + extent.y, std::max(capsule.start.z, capsule.end.z) + extent.z}};
			}

			void MoveObject(Object& object, const Vector3& offset) { object.SetWorldPosition(Add(object.transform.position, offset)); }

			bool GridRange(const Bounds& bounds, std::array<std::int64_t, 6>& range) {
				const float values[6] = {bounds.minimum.x, bounds.minimum.y, bounds.minimum.z, bounds.maximum.x, bounds.maximum.y, bounds.maximum.z};
				for (int axis = 0; axis < 6; ++axis) {
					if (!std::isfinite(values[axis]) || std::abs(values[axis]) > 1.0e7f) return false;
					range[axis] = static_cast<std::int64_t>(std::floor(values[axis] / gridCellSize));
				}
				return (range[3] - range[0] + 1) * (range[4] - range[1] + 1) * (range[5] - range[2] + 1) <= gridCellLimit;
			}

			std::uint64_t GridKey(std::int64_t x, std::int64_t y, std::int64_t z) {
				return (static_cast<std::uint64_t>(x & 0x1FFFFF) << 42) | (static_cast<std::uint64_t>(y & 0x1FFFFF) << 21) | static_cast<std::uint64_t>(z & 0x1FFFFF);
			}

			template <typename Visit>
			void ForEachStatic(const Bounds& bounds, const Visit& visit) {
				++queryStamp;
				auto test = [&](std::size_t index) {
					if (queryVisits[index] == queryStamp) return;
					queryVisits[index] = queryStamp;
					if (Overlaps(bounds, colliderRecords[index].bounds)) visit(colliderRecords[index]);
				};
				std::array<std::int64_t, 6> range;
				if (!GridRange(bounds, range)) {
					for (const auto index : staticTargets) test(index);
					return;
				}
				for (const auto index : largeTargets) test(index);
				for (auto x = range[0]; x <= range[3]; ++x) for (auto y = range[1]; y <= range[4]; ++y) for (auto z = range[2]; z <= range[5]; ++z) {
					const auto cell = staticGrid.find(GridKey(x, y, z));
					if (cell != staticGrid.end()) for (const auto index : cell->second) test(index);
				}
			}

			template <typename T>
			void PruneCache(T& cache) {
				for (auto entry = cache.begin(); entry != cache.end();) {
					if (entry->second.generation != cacheGeneration) entry = cache.erase(entry);
					else ++entry;
				}
			}

			void SyncColliders(Scene& scene) {
				++cacheGeneration;
				colliderRecords.clear();
				staticTargets.clear();
				dynamicPrimitives.clear();
				bodyTargets.clear();
				largeTargets.clear();
				bodyRecords.clear();
				for (auto& [key, cell] : staticGrid) cell.clear();
				for (const auto& owned : scene.Objects()) {
					Object* object = owned.get();
					if (!object->initializedForApp) continue;
					Collider* collider = object->GetComponent<Collider>();
					const CollisionType type = collider ? ColliderType(*object, *collider) : CollisionType::None;
					auto* body = object->GetComponent<PhysicsBody>();
					if (body) bodyRecords.push_back({object, body, type != CollisionType::None ? collider : nullptr});
					if (!collider || type == CollisionType::None) continue;
					ColliderRecord record{object, collider, body, {}, {}, {}};
					record.type = type;
					for (Object* ancestor = object->parent; ancestor; ancestor = ancestor->parent) if (ancestor->GetComponent<PhysicsBody>()) { record.liveTransform = true; break; }
					if (record.type == CollisionType::Capsule) {
						record.capsule = WorldCapsule(*object, *collider);
						record.bounds = CapsuleBounds(record.capsule);
					}
					else if (record.type == CollisionType::Mesh) {
						record.data = CollisionMesh(*object, *collider);
						if (!record.data || record.data->vertices.empty()) continue;
						record.ownerMesh = std::holds_alternative<std::monostate>(collider->mesh) ? object->GetComponent<Mesh>() : nullptr;
						record.tree = &GetTree(*record.data, record.ownerMesh);
						const Bounds dataBounds = record.ownerMesh ? GetMeshBounds(*record.ownerMesh) : record.data == &BuiltinPlane() ? Bounds{{-0.5f, -0.5f, 0.0f}, {0.5f, 0.5f, 0.0f}} : DataBounds(*record.data);
						Vector3 objectAxes[3];
						GetAxes(object->transform, objectAxes);
						record.transform = CollisionMeshTransform(*object, *collider, *record.data, &dataBounds, objectAxes);
						GetAxes(record.transform, record.axes);
						record.bounds = TransformBounds(dataBounds, Model(record.transform, record.axes));
					}
					else {
						record.box = WorldBox(*object, *collider);
						record.bounds = BoxBounds(record.box);
					}
					const std::size_t index = colliderRecords.size();
					if (body) {
						bodyTargets.push_back(index);
						if (type == CollisionType::Cube || type == CollisionType::Capsule) dynamicPrimitives.push_back(index);
					}
					else {
						staticTargets.push_back(index);
						std::array<std::int64_t, 6> range;
						if (!GridRange(record.bounds, range)) largeTargets.push_back(index);
						else for (auto x = range[0]; x <= range[3]; ++x) for (auto y = range[1]; y <= range[4]; ++y) for (auto z = range[2]; z <= range[5]; ++z) staticGrid[GridKey(x, y, z)].push_back(index);
					}
					colliderRecords.push_back(record);
				}
				queryVisits.assign(colliderRecords.size(), 0);
				queryStamp = 0;
				collidersStale = false;
				PruneCache(meshBounds);
				PruneCache(meshTrees);
			}

			void ExtendSweptBounds(Bounds& bounds, const Vector3& displacement) {
				bounds.minimum.x += std::min(0.0f, displacement.x);
				bounds.minimum.y += std::min(0.0f, displacement.y);
				bounds.minimum.z += std::min(0.0f, displacement.z);
				bounds.maximum.x += std::max(0.0f, displacement.x);
				bounds.maximum.y += std::max(0.0f, displacement.y);
				bounds.maximum.z += std::max(0.0f, displacement.z);
			}

			Bounds SweptBounds(const Capsule& capsule, const Vector3& displacement) {
				Bounds bounds = CapsuleBounds(capsule);
				const Vector3 margin{skinWidth, skinWidth, skinWidth};
				bounds.minimum = Subtract(bounds.minimum, margin);
				bounds.maximum = Add(bounds.maximum, margin);
				ExtendSweptBounds(bounds, displacement);
				return bounds;
			}

			Bounds SweptBounds(const Box& box, const Vector3& displacement) {
				Bounds bounds = BoxBounds(box);
				ExtendSweptBounds(bounds, displacement);
				return bounds;
			}

			float Radius(const Box& box, const Vector3& axis) {
				return box.halfSize[0] * std::abs(Dot(box.axes[0], axis)) + box.halfSize[1] * std::abs(Dot(box.axes[1], axis)) + box.halfSize[2] * std::abs(Dot(box.axes[2], axis));
			}

			Vector3 ClosestPointOnTriangle(const Vector3& point, const Vector3 (&triangle)[3]) {
				const Vector3 ab = Subtract(triangle[1], triangle[0]);
				const Vector3 ac = Subtract(triangle[2], triangle[0]);
				const Vector3 ap = Subtract(point, triangle[0]);
				const float d1 = Dot(ab, ap), d2 = Dot(ac, ap);
				if (d1 <= 0.0f && d2 <= 0.0f) return triangle[0];
				const Vector3 bp = Subtract(point, triangle[1]);
				const float d3 = Dot(ab, bp), d4 = Dot(ac, bp);
				if (d3 >= 0.0f && d4 <= d3) return triangle[1];
				const float vc = d1 * d4 - d3 * d2;
				if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return Add(triangle[0], Scale(ab, d1 / (d1 - d3)));
				const Vector3 cp = Subtract(point, triangle[2]);
				const float d5 = Dot(ab, cp), d6 = Dot(ac, cp);
				if (d6 >= 0.0f && d5 <= d6) return triangle[2];
				const float vb = d5 * d2 - d1 * d6;
				if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return Add(triangle[0], Scale(ac, d2 / (d2 - d6)));
				const float va = d3 * d6 - d5 * d4;
				if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f) return Add(triangle[1], Scale(Subtract(triangle[2], triangle[1]), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
				const float inverse = 1.0f / (va + vb + vc);
				return Add(triangle[0], Add(Scale(ab, vb * inverse), Scale(ac, vc * inverse)));
			}

			void ClosestPointsOnSegments(const Vector3& firstStart, const Vector3& firstEnd, const Vector3& secondStart, const Vector3& secondEnd, Vector3& firstPoint, Vector3& secondPoint) {
				const Vector3 firstDirection = Subtract(firstEnd, firstStart), secondDirection = Subtract(secondEnd, secondStart), between = Subtract(firstStart, secondStart);
				const float a = Dot(firstDirection, firstDirection), e = Dot(secondDirection, secondDirection), f = Dot(secondDirection, between);
				float firstParameter = 0.0f, secondParameter = 0.0f;
				if (a <= axisEpsilon && e <= axisEpsilon) {
					firstPoint = firstStart;
					secondPoint = secondStart;
					return;
				}
				if (a <= axisEpsilon) secondParameter = std::clamp(f / e, 0.0f, 1.0f);
				else {
					const float c = Dot(firstDirection, between);
					if (e <= axisEpsilon) firstParameter = std::clamp(-c / a, 0.0f, 1.0f);
					else {
						const float b = Dot(firstDirection, secondDirection), denominator = a * e - b * b;
						if (denominator != 0.0f) firstParameter = std::clamp((b * f - c * e) / denominator, 0.0f, 1.0f);
						secondParameter = (b * firstParameter + f) / e;
						if (secondParameter < 0.0f) {
							secondParameter = 0.0f;
							firstParameter = std::clamp(-c / a, 0.0f, 1.0f);
						}
						else if (secondParameter > 1.0f) {
							secondParameter = 1.0f;
							firstParameter = std::clamp((b - c) / a, 0.0f, 1.0f);
						}
					}
				}
				firstPoint = Add(firstStart, Scale(firstDirection, firstParameter));
				secondPoint = Add(secondStart, Scale(secondDirection, secondParameter));
			}

			void ClosestPointsOnSegmentTriangle(const Vector3& start, const Vector3& end, const Vector3 (&triangle)[3], Vector3& segmentPoint, Vector3& trianglePoint) {
				const Vector3 direction = Subtract(end, start), edge0 = Subtract(triangle[1], triangle[0]), edge1 = Subtract(triangle[2], triangle[0]);
				const Vector3 cross = Cross(direction, edge1);
				const float determinant = Dot(edge0, cross);
				if (std::abs(determinant) > axisEpsilon) {
					const float inverse = 1.0f / determinant;
					const Vector3 fromStart = Subtract(start, triangle[0]);
					const float u = Dot(fromStart, cross) * inverse;
					const Vector3 q = Cross(fromStart, edge0);
					const float v = Dot(direction, q) * inverse;
					const float t = Dot(edge1, q) * inverse;
					if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f && t >= 0.0f && t <= 1.0f) {
						segmentPoint = Add(start, Scale(direction, t));
						trianglePoint = segmentPoint;
						return;
					}
				}
				segmentPoint = start;
				trianglePoint = ClosestPointOnTriangle(start, triangle);
				Vector3 separation = Subtract(segmentPoint, trianglePoint);
				float minimum = Dot(separation, separation);
				Vector3 candidateSegment = end, candidateTriangle = ClosestPointOnTriangle(end, triangle);
				separation = Subtract(candidateSegment, candidateTriangle);
				float distance = Dot(separation, separation);
				if (distance < minimum) { minimum = distance; segmentPoint = candidateSegment; trianglePoint = candidateTriangle; }
				for (int edge = 0; edge < 3; ++edge) {
					ClosestPointsOnSegments(start, end, triangle[edge], triangle[(edge + 1) % 3], candidateSegment, candidateTriangle);
					separation = Subtract(candidateSegment, candidateTriangle);
					distance = Dot(separation, separation);
					if (distance < minimum) { minimum = distance; segmentPoint = candidateSegment; trianglePoint = candidateTriangle; }
				}
			}

			void GetBoxCorners(const Box& box, Vector3 (&corners)[8]) {
				const Vector3 halfAxes[3] = {Scale(box.axes[0], box.halfSize[0]), Scale(box.axes[1], box.halfSize[1]), Scale(box.axes[2], box.halfSize[2])};
				for (int corner = 0; corner < 8; ++corner) corners[corner] = Add(box.center, Add(corner & 1 ? halfAxes[0] : Scale(halfAxes[0], -1.0f), Add(corner & 2 ? halfAxes[1] : Scale(halfAxes[1], -1.0f), corner & 4 ? halfAxes[2] : Scale(halfAxes[2], -1.0f))));
			}

			void GetBoxTriangles(const Box& box, Vector3 (&triangles)[12][3]) {
				Vector3 corners[8];
				GetBoxCorners(box, corners);
				const int indices[12][3] = {{1, 3, 7}, {1, 7, 5}, {0, 4, 6}, {0, 6, 2}, {2, 6, 7}, {2, 7, 3}, {0, 1, 5}, {0, 5, 4}, {4, 5, 7}, {4, 7, 6}, {0, 2, 3}, {0, 3, 1}};
				for (int index = 0; index < 12; ++index) for (int vertex = 0; vertex < 3; ++vertex) triangles[index][vertex] = corners[indices[index][vertex]];
			}

			int BuildNode(MeshTree& tree, const std::vector<Bounds>& bounds, const std::vector<Vector3>& centersData, std::uint32_t first, std::uint32_t count) {
				const int nodeIndex = static_cast<int>(tree.nodes.size());
				tree.nodes.emplace_back();
				BvhNode node;
				node.bounds = EmptyBounds();
				Bounds centers = EmptyBounds();
				for (std::uint32_t index = first; index < first + count; ++index) {
					const auto triangle = tree.order[index];
					Include(node.bounds, bounds[triangle].minimum);
					Include(node.bounds, bounds[triangle].maximum);
					Include(centers, centersData[triangle]);
				}
				if (count <= trianglesPerLeaf) {
					node.first = first;
					node.count = count;
					tree.nodes[nodeIndex] = node;
					return nodeIndex;
				}
				const Vector3 extent{centers.maximum.x - centers.minimum.x, centers.maximum.y - centers.minimum.y, centers.maximum.z - centers.minimum.z};
				int axis = extent.y > extent.x ? 1 : 0;
				if ((axis == 0 ? extent.x : extent.y) < extent.z) axis = 2;
				const std::uint32_t middle = first + count / 2;
				std::nth_element(tree.order.begin() + first, tree.order.begin() + middle, tree.order.begin() + first + count, [&](std::uint32_t a, std::uint32_t b) {
					const Vector3& left = centersData[a];
					const Vector3& right = centersData[b];
					return axis == 0 ? left.x < right.x : axis == 1 ? left.y < right.y : left.z < right.z;
				});
				node.left = BuildNode(tree, bounds, centersData, first, middle - first);
				node.right = BuildNode(tree, bounds, centersData, middle, first + count - middle);
				tree.nodes[nodeIndex] = node;
				return nodeIndex;
			}

			struct PositionHash {
				std::size_t operator()(const std::array<float, 3>& position) const {
					std::size_t hash = 0;
					for (float value : position) hash ^= std::hash<float>{}(value) + 0x9e3779b9u + (hash << 6) + (hash >> 2);
					return hash;
				}
			};

			MeshTree BuildTree(const MeshData& data, const Mesh* ownerMesh) {
				MeshTree tree;
				if (ownerMesh) tree.revision.Set(*ownerMesh);
				tree.ownerSource = ownerMesh != nullptr;
				if (!data.Validate()) return tree;
				const std::size_t triangleCount = data.indices.size() / 3;
				tree.triangles.reserve(triangleCount);
				tree.order.reserve(triangleCount);
				tree.nodes.reserve(triangleCount / 2 + 1);
				std::vector<Bounds> bounds;
				std::vector<Vector3> centers;
				bounds.reserve(triangleCount);
				centers.reserve(triangleCount);
				float signedVolume = 0.0f;
				std::unordered_map<std::array<float, 3>, std::uint32_t, PositionHash> positionIds;
				positionIds.reserve(data.vertices.size());
				std::vector<std::uint32_t> vertexIds;
				vertexIds.reserve(data.vertices.size());
				for (const auto& vertex : data.vertices) {
					const auto& point = vertex.position;
					vertexIds.push_back(positionIds.try_emplace({point.x, point.y, point.z}, static_cast<std::uint32_t>(positionIds.size())).first->second);
				}
				struct EdgeUse {
					unsigned count = 0;
					int direction = 0;
				};
				std::unordered_map<std::uint64_t, EdgeUse> edges;
				edges.reserve(triangleCount * 2);
				for (std::size_t index = 0; index + 2 < data.indices.size(); index += 3) {
					const Vector3& a = data.vertices[data.indices[index]].position;
					const Vector3& b = data.vertices[data.indices[index + 1]].position;
					const Vector3& c = data.vertices[data.indices[index + 2]].position;
					const Vector3 edgeA = Subtract(b, a);
					const Vector3 edgeB = Subtract(c, a);
					if (Length(Cross(edgeA, edgeB)) <= axisEpsilon * Length(edgeA) * Length(edgeB)) continue;
					for (int corner = 0; corner < 3; ++corner) {
						const auto first = vertexIds[data.indices[index + corner]];
						const auto second = vertexIds[data.indices[index + (corner + 1) % 3]];
						const std::uint64_t key = (static_cast<std::uint64_t>(std::min(first, second)) << 32) | std::max(first, second);
						auto& edge = edges[key];
						++edge.count;
						edge.direction += first < second ? 1 : -1;
					}
					Triangle triangle{};
					triangle.indices[0] = data.indices[index];
					triangle.indices[1] = data.indices[index + 1];
					triangle.indices[2] = data.indices[index + 2];
					Bounds triangleBounds = EmptyBounds();
					Include(triangleBounds, a);
					Include(triangleBounds, b);
					Include(triangleBounds, c);
					bounds.push_back(triangleBounds);
					centers.push_back(Scale(Add(Add(a, b), c), 1.0f / 3.0f));
					tree.triangles.push_back(triangle);
					tree.order.push_back(static_cast<std::uint32_t>(tree.triangles.size() - 1));
					signedVolume += Dot(a, Cross(b, c)) / 6.0f;
				}
				tree.closed = !edges.empty() && std::all_of(edges.begin(), edges.end(), [](const auto& edge) { return edge.second.count == 2 && edge.second.direction == 0; });
				tree.winding = tree.closed && signedVolume < 0.0f ? -1.0f : 1.0f;
				if (!tree.triangles.empty()) BuildNode(tree, bounds, centers, 0, static_cast<std::uint32_t>(tree.triangles.size()));
				return tree;
			}

			std::uint64_t GeometrySignature(const MeshData& data) {
				std::uint64_t hash = 1469598103934665603ull;
				const auto add = [&](std::uint64_t value) {
					hash = (hash ^ value) * 1099511628211ull;
				};
				add(data.vertices.size());
				add(data.indices.size());
				for (const auto& vertex : data.vertices) {
					add(std::hash<float>{}(vertex.position.x));
					add(std::hash<float>{}(vertex.position.y));
					add(std::hash<float>{}(vertex.position.z));
				}
				for (auto index : data.indices) add(index);
				return hash;
			}

			MeshTree& GetTree(const MeshData& data, const Mesh* ownerMesh = nullptr) {
				if (&data == &BuiltinPlane()) { static MeshTree planeTree = BuildTree(BuiltinPlane(), nullptr); return planeTree; }
				auto [entry, inserted] = meshTrees.try_emplace(&data);
				if (!ownerMesh && !inserted && !entry->second.ownerSource && entry->second.checkedGeneration == cacheGeneration) return entry->second;
				const std::uint64_t signature = ownerMesh ? 0 : GeometrySignature(data);
				const bool changed = ownerMesh ? !entry->second.ownerSource || !entry->second.revision.Matches(*ownerMesh) : entry->second.ownerSource || entry->second.signature != signature;
				if (inserted || changed) {
					entry->second = BuildTree(data, ownerMesh);
					if (!ownerMesh) entry->second.signature = signature;
				}
				entry->second.generation = cacheGeneration;
				entry->second.checkedGeneration = cacheGeneration;
				return entry->second;
			}

			template <typename Visitor>
			void QueryNode(const MeshTree& tree, int nodeIndex, const Bounds& queryBounds, const Visitor& visit) {
				const BvhNode& node = tree.nodes[nodeIndex];
				if (!Overlaps(node.bounds, queryBounds)) return;
				if (node.count) {
					for (std::uint32_t index = node.first; index < node.first + node.count; ++index) visit(tree.order[index]);
					return;
				}
				QueryNode(tree, node.left, queryBounds, visit);
				QueryNode(tree, node.right, queryBounds, visit);
			}

			template <typename Visitor>
			void QueryTree(const MeshTree& tree, const Transform& transform, const Bounds& queryBounds, const Vector3 (&axes)[3], const Visitor& visit) {
				if (tree.nodes.empty()) return;
				if (std::abs(TransformAccess::Scale(transform).x) < axisEpsilon || std::abs(TransformAccess::Scale(transform).y) < axisEpsilon || std::abs(TransformAccess::Scale(transform).z) < axisEpsilon) {
					for (const auto index : tree.order) visit(index);
					return;
				}
				const Vector3 center = Subtract(Scale(Add(queryBounds.minimum, queryBounds.maximum), 0.5f), transform.position);
				const Vector3 extent = Scale(Subtract(queryBounds.maximum, queryBounds.minimum), 0.5f);
				const Vector3 localCenter{Dot(center, axes[0]) / TransformAccess::Scale(transform).x, Dot(center, axes[1]) / TransformAccess::Scale(transform).y, Dot(center, axes[2]) / TransformAccess::Scale(transform).z};
				const auto radius = [&](const Vector3& axis, float scale) { return (std::abs(axis.x) * extent.x + std::abs(axis.y) * extent.y + std::abs(axis.z) * extent.z) / std::abs(scale); };
				const Vector3 localExtent{radius(axes[0], TransformAccess::Scale(transform).x), radius(axes[1], TransformAccess::Scale(transform).y), radius(axes[2], TransformAccess::Scale(transform).z)};
				Bounds localBounds{Subtract(localCenter, localExtent), Add(localCenter, localExtent)};
				const Vector3 padding{axisEpsilon, axisEpsilon, axisEpsilon};
				localBounds.minimum = Subtract(localBounds.minimum, padding);
				localBounds.maximum = Add(localBounds.maximum, padding);
				QueryNode(tree, 0, localBounds, visit);
			}

			struct RaySlabs {
				float origins[3], directions[3], reciprocals[3];
				bool zero[3], finiteReciprocal[3];
				RaySlabs(const Vector3& origin, const Vector3& direction) : origins{origin.x, origin.y, origin.z}, directions{direction.x, direction.y, direction.z} {
					for (int axis = 0; axis < 3; ++axis) {
						zero[axis] = directions[axis] == 0.0f;
						reciprocals[axis] = zero[axis] ? 0.0f : 1.0f / directions[axis];
						finiteReciprocal[axis] = std::isfinite(reciprocals[axis]);
					}
				}
			};

			float RayBounds(const Bounds& bounds, const RaySlabs& ray, float distance) {
				float enter = 0.0f;
				const float minimum[3] = {bounds.minimum.x, bounds.minimum.y, bounds.minimum.z};
				const float maximum[3] = {bounds.maximum.x, bounds.maximum.y, bounds.maximum.z};
				for (int axis = 0; axis < 3; ++axis) {
					if (ray.zero[axis]) {
						if (ray.origins[axis] < minimum[axis] || ray.origins[axis] > maximum[axis]) return -1.0f;
						continue;
					}
					const float first = minimum[axis] - ray.origins[axis], second = maximum[axis] - ray.origins[axis];
					float near = ray.finiteReciprocal[axis] ? first * ray.reciprocals[axis] : first / ray.directions[axis];
					float far = ray.finiteReciprocal[axis] ? second * ray.reciprocals[axis] : second / ray.directions[axis];
					if (near > far) std::swap(near, far);
					enter = std::max(enter, near);
					distance = std::min(distance, far);
					if (enter > distance) return -1.0f;
				}
				return enter;
			}

			bool RayNode(const MeshTree& tree, const MeshData& data, int index, const Vector3& origin, const Vector3& ray, const RaySlabs& slabs, float rayLength, float& distance, Vector3& normal) {
				const auto& node = tree.nodes[index];
				bool found = false;
				if (node.count) {
					for (std::uint32_t entry = node.first; entry < node.first + node.count; ++entry) {
						const auto& triangle = tree.triangles[tree.order[entry]];
						const Vector3 a = data.vertices[triangle.indices[0]].position;
						const Vector3 edgeA = Subtract(data.vertices[triangle.indices[1]].position, a);
						const Vector3 edgeB = Subtract(data.vertices[triangle.indices[2]].position, a);
						const Vector3 perpendicular = Cross(ray, edgeB);
						const float determinant = Dot(edgeA, perpendicular);
						if (std::abs(determinant) <= axisEpsilon * Length(edgeA) * Length(edgeB) * rayLength) continue;
						const float inverseDeterminant = 1.0f / determinant;
						const Vector3 offset = Subtract(origin, a);
						const float u = Dot(offset, perpendicular) * inverseDeterminant;
						if (u < 0.0f || u > 1.0f) continue;
						const Vector3 cross = Cross(offset, edgeA);
						const float v = Dot(ray, cross) * inverseDeterminant;
						if (v < 0.0f || u + v > 1.0f) continue;
						const float candidate = Dot(edgeB, cross) * inverseDeterminant;
						if (candidate < 0.0f || candidate > distance) continue;
						distance = candidate;
						normal = Cross(edgeA, edgeB);
						found = true;
					}
					return found;
				}
				const float left = RayBounds(tree.nodes[node.left].bounds, slabs, distance);
				const float right = RayBounds(tree.nodes[node.right].bounds, slabs, distance);
				const bool leftFirst = left >= 0.0f && (right < 0.0f || left <= right);
				const float firstEntry = leftFirst ? left : right;
				const float secondEntry = leftFirst ? right : left;
				if (firstEntry >= 0.0f && firstEntry <= distance) found = RayNode(tree, data, leftFirst ? node.left : node.right, origin, ray, slabs, rayLength, distance, normal);
				if (secondEntry >= 0.0f && secondEntry <= distance) found = RayNode(tree, data, leftFirst ? node.right : node.left, origin, ray, slabs, rayLength, distance, normal) || found;
				return found;
			}

			bool TestBoxAxis(const Box& a, const Box& b, const Vector3& delta, const Vector3& axis, float& penetration, Vector3& normal) {
				const float axisLength = Length(axis);
				if (axisLength < axisEpsilon) return true;
				const Vector3 unitAxis = Scale(axis, 1.0f / axisLength);
				const float signedProjection = Dot(delta, unitAxis);
				const float overlap = Radius(a, unitAxis) + Radius(b, unitAxis) - std::abs(signedProjection);
				if (overlap <= 0.0f) return false;
				if (overlap < penetration) {
					penetration = overlap;
					normal = signedProjection >= 0.0f ? unitAxis : Scale(unitAxis, -1.0f);
				}
				return true;
			}

			bool OverlapBoxes(const Box& a, const Box& b, Contact& contact) {
				float penetration = std::numeric_limits<float>::max();
				Vector3 normal;
				const Vector3 delta = Subtract(b.center, a.center);
				for (int axis = 0; axis < 3; ++axis) if (!TestBoxAxis(a, b, delta, a.axes[axis], penetration, normal) || !TestBoxAxis(a, b, delta, b.axes[axis], penetration, normal)) return false;
				for (int axisA = 0; axisA < 3; ++axisA) for (int axisB = 0; axisB < 3; ++axisB) if (!TestBoxAxis(a, b, delta, Cross(a.axes[axisA], b.axes[axisB]), penetration, normal)) return false;
				contact.penetration = penetration;
				contact.normal = normal;
				contact.surfaceNormal = Scale(normal, -1.0f);
				contact.hit = true;
				return true;
			}

			bool TestTriangleAxis(const Box& box, const Vector3 (&triangle)[3], const Vector3& triangleCenter, const Vector3& axis, float& penetration, Vector3& normal, bool preparedUnit = false) {
				const float axisLength = preparedUnit ? 1.0f : Length(axis);
				if (axisLength < axisEpsilon) return true;
				const Vector3 unitAxis = preparedUnit ? axis : Scale(axis, 1.0f / axisLength);
				const float boxCenter = Dot(box.center, unitAxis);
				const float boxRadius = Radius(box, unitAxis);
				const float boxMinimum = boxCenter - boxRadius;
				const float boxMaximum = boxCenter + boxRadius;
				const float projection0 = Dot(triangle[0], unitAxis);
				const float projection1 = Dot(triangle[1], unitAxis);
				const float projection2 = Dot(triangle[2], unitAxis);
				const float triangleMinimum = std::min(projection0, std::min(projection1, projection2));
				const float triangleMaximum = std::max(projection0, std::max(projection1, projection2));
				float overlap;
				if (triangleMaximum - triangleMinimum < 0.0001f) {
					if (triangleMinimum < boxMinimum || triangleMinimum > boxMaximum) return false;
					overlap = std::min(boxMaximum - triangleMinimum, triangleMinimum - boxMinimum);
				}
				else {
					overlap = std::min(boxMaximum, triangleMaximum) - std::max(boxMinimum, triangleMinimum);
					if (overlap <= 0.0f) return false;
				}
				if (overlap < penetration) {
					penetration = overlap;
					normal = Dot(Subtract(triangleCenter, box.center), unitAxis) >= 0.0f ? unitAxis : Scale(unitAxis, -1.0f);
				}
				return true;
			}

			bool OverlapTriangleBox(const Vector3 (&triangle)[3], const Box& box, float winding, bool closed, Contact& contact) {
				const Vector3 edge0 = Subtract(triangle[1], triangle[0]);
				const Vector3 edge1 = Subtract(triangle[2], triangle[1]);
				const Vector3 edge2 = Subtract(triangle[0], triangle[2]);
				const Vector3 face = Cross(edge0, Subtract(triangle[2], triangle[0]));
				const float faceLength = Length(face);
				if (faceLength < axisEpsilon) return false;
				const Vector3 unitFace = Scale(face, 1.0f / faceLength);
				const Vector3 outward = Scale(face, winding / faceLength);
				if (closed && Dot(Subtract(box.center, triangle[0]), outward) < -skinWidth) return false;
				float penetration = std::numeric_limits<float>::max();
				Vector3 normal;
				const Vector3 triangleCenter = Scale(Add(Add(triangle[0], triangle[1]), triangle[2]), 1.0f / 3.0f);
				for (const auto& axis : box.axes) if (!TestTriangleAxis(box, triangle, triangleCenter, axis, penetration, normal)) return false;
				if (!TestTriangleAxis(box, triangle, triangleCenter, unitFace, penetration, normal, true)) return false;
				const Vector3 edges[3] = {edge0, edge1, edge2};
				for (const auto& boxAxis : box.axes) for (const auto& edge : edges) if (!TestTriangleAxis(box, triangle, triangleCenter, Cross(boxAxis, edge), penetration, normal)) return false;
				contact.penetration = penetration;
				contact.normal = normal;
				contact.surfaceNormal = closed ? outward : Scale(normal, -1.0f);
				contact.hit = true;
				return true;
			}

			bool UpdateSweepInterval(float first, float second, const Vector3& axis, float& enter, float& exit, Vector3& enterAxis);

			bool SweepAxis(const Box& box, const Vector3 (&triangle)[3], const Vector3& displacement, const Vector3& axis, float& enter, float& exit, Vector3& enterAxis, bool preparedUnit = false) {
				const float axisLength = preparedUnit ? 1.0f : Length(axis);
				if (axisLength < axisEpsilon) return true;
				const Vector3 unitAxis = preparedUnit ? axis : Scale(axis, 1.0f / axisLength);
				const float boxCenter = Dot(box.center, unitAxis);
				const float boxRadius = Radius(box, unitAxis);
				const float projection0 = Dot(triangle[0], unitAxis);
				const float projection1 = Dot(triangle[1], unitAxis);
				const float projection2 = Dot(triangle[2], unitAxis);
				const float triangleMinimum = std::min(projection0, std::min(projection1, projection2));
				const float triangleMaximum = std::max(projection0, std::max(projection1, projection2));
				const float speed = Dot(displacement, unitAxis);
				const float boxMinimum = boxCenter - boxRadius;
				const float boxMaximum = boxCenter + boxRadius;
				if (std::abs(speed) < axisEpsilon) return boxMaximum >= triangleMinimum && boxMinimum <= triangleMaximum;
				const float first = (triangleMinimum - boxMaximum) / speed;
				const float second = (triangleMaximum - boxMinimum) / speed;
				return UpdateSweepInterval(first, second, unitAxis, enter, exit, enterAxis);
			}

			bool SweepTriangleBox(const Vector3 (&triangle)[3], const Box& box, const Vector3& displacement, float winding, bool closed, Contact& contact) {
				const Vector3 edge0 = Subtract(triangle[1], triangle[0]);
				const Vector3 edge1 = Subtract(triangle[2], triangle[1]);
				const Vector3 edge2 = Subtract(triangle[0], triangle[2]);
				const Vector3 face = Cross(edge0, Subtract(triangle[2], triangle[0]));
				const float faceLength = Length(face);
				if (faceLength < axisEpsilon) return false;
				const Vector3 unitFace = Scale(face, 1.0f / faceLength);
				const Vector3 outward = Scale(face, winding / faceLength);
				if (closed && (Dot(Subtract(box.center, triangle[0]), outward) < -skinWidth || Dot(displacement, outward) >= 0.0f)) return false;
				float enter = 0.0f;
				float exit = 1.0f;
				Vector3 enterAxis;
				for (const auto& axis : box.axes) if (!SweepAxis(box, triangle, displacement, axis, enter, exit, enterAxis)) return false;
				if (!SweepAxis(box, triangle, displacement, unitFace, enter, exit, enterAxis, true)) return false;
				const Vector3 edges[3] = {edge0, edge1, edge2};
				for (const auto& boxAxis : box.axes) for (const auto& edge : edges) if (!SweepAxis(box, triangle, displacement, Cross(boxAxis, edge), enter, exit, enterAxis)) return false;
				if (enterAxis.x == 0.0f && enterAxis.y == 0.0f && enterAxis.z == 0.0f) return false;
				if (enter < 0.0f || enter > 1.0f || exit < 0.0f) return false;
				const Vector3 boxAtImpact = Add(box.center, Scale(displacement, enter));
				const Vector3 triangleCenter = Scale(Add(Add(triangle[0], triangle[1]), triangle[2]), 1.0f / 3.0f);
				contact.time = enter;
				contact.normal = Dot(Subtract(triangleCenter, boxAtImpact), enterAxis) >= 0.0f ? enterAxis : Scale(enterAxis, -1.0f);
				contact.surfaceNormal = closed ? outward : Scale(contact.normal, -1.0f);
				contact.hit = true;
				return true;
			}

			bool OverlapCapsuleTriangle(const Capsule& capsule, const Vector3 (&triangle)[3], float winding, bool closed, Contact& contact) {
				const Vector3 face = Cross(Subtract(triangle[1], triangle[0]), Subtract(triangle[2], triangle[0]));
				const float faceLength = Length(face);
				if (faceLength < axisEpsilon) return false;
				const Vector3 outward = Scale(face, winding / faceLength);
				Vector3 segmentPoint, trianglePoint;
				ClosestPointsOnSegmentTriangle(capsule.start, capsule.end, triangle, segmentPoint, trianglePoint);
				const Vector3 difference = Subtract(trianglePoint, segmentPoint);
				const float distance = Length(difference);
				if (distance >= capsule.radius || (closed && Dot(Subtract(segmentPoint, triangle[0]), outward) < -skinWidth)) return false;
				contact.normal = distance > axisEpsilon ? Scale(difference, 1.0f / distance) : Scale(outward, -1.0f);
				contact.surfaceNormal = !closed && Dot(outward, difference) > 0.0f ? Scale(outward, -1.0f) : outward;
				contact.point = trianglePoint;
				contact.penetration = capsule.radius - distance;
				contact.hit = true;
				return true;
			}

			bool SweepCapsuleTriangle(const Capsule& capsule, const Vector3 (&triangle)[3], const Vector3& displacement, float displacementLength, float winding, bool closed, Contact& contact) {
				const Vector3 face = Cross(Subtract(triangle[1], triangle[0]), Subtract(triangle[2], triangle[0]));
				const float faceLength = Length(face);
				if (faceLength < axisEpsilon) return false;
				const Vector3 outward = Scale(face, winding / faceLength);
				float time = 0.0f;
				for (int iteration = 0; iteration < 12; ++iteration) {
					const Vector3 offset = Scale(displacement, time);
					const Vector3 start = Add(capsule.start, offset);
					const Vector3 end = Add(capsule.end, offset);
					Vector3 segmentPoint, trianglePoint;
					ClosestPointsOnSegmentTriangle(start, end, triangle, segmentPoint, trianglePoint);
					const Vector3 difference = Subtract(trianglePoint, segmentPoint);
					const float distance = Length(difference);
					if (closed && Dot(Subtract(segmentPoint, triangle[0]), outward) < -skinWidth) return false;
					if (distance <= capsule.radius + skinWidth + axisEpsilon) {
						if (closed && Dot(displacement, outward) >= -axisEpsilon * displacementLength) return false;
						const Vector3 normal = distance > axisEpsilon ? Scale(difference, 1.0f / distance) : Scale(outward, -1.0f);
						const Vector3 surfaceNormal = !closed && Dot(outward, difference) > 0.0f ? Scale(outward, -1.0f) : outward;
						if (Dot(normal, surfaceNormal) < -0.9999f && Dot(displacement, surfaceNormal) >= -axisEpsilon * displacementLength) return false;
						if (time <= axisEpsilon && Dot(displacement, normal) <= axisEpsilon) return false;
						contact.time = time;
						contact.normal = normal;
						contact.surfaceNormal = surfaceNormal;
						contact.point = trianglePoint;
						contact.hit = true;
						return true;
					}
					const Vector3 normal = Scale(difference, 1.0f / distance);
					const float closingSpeed = Dot(displacement, normal);
					if (closingSpeed <= axisEpsilon) return false;
					time += (distance - capsule.radius - skinWidth) / closingSpeed;
					if (time > 1.0f) return false;
				}
				return false;
			}

			bool UpdateSweepInterval(float first, float second, const Vector3& axis, float& enter, float& exit, Vector3& enterAxis) {
				const float axisEnter = std::min(first, second);
				const float axisExit = std::max(first, second);
				if (axisEnter > enter || (enterAxis.x == 0.0f && enterAxis.y == 0.0f && enterAxis.z == 0.0f && axisEnter >= enter)) {
					enter = axisEnter;
					enterAxis = axis;
				}
				exit = std::min(exit, axisExit);
				return enter <= exit;
			}

			bool SweepBoxAxis(const Box& a, const Box& b, const Vector3& centerDelta, const Vector3& displacement, const Vector3& axis, float& enter, float& exit, Vector3& enterAxis) {
				const float axisLength = Length(axis);
				if (axisLength < axisEpsilon) return true;
				const Vector3 unitAxis = Scale(axis, 1.0f / axisLength);
				const float projectedCenterDelta = Dot(centerDelta, unitAxis);
				const float radius = Radius(a, unitAxis) + Radius(b, unitAxis);
				const float speed = Dot(displacement, unitAxis);
				if (std::abs(speed) < axisEpsilon) return std::abs(projectedCenterDelta) <= radius;
				const float first = (projectedCenterDelta - radius) / speed;
				const float second = (projectedCenterDelta + radius) / speed;
				return UpdateSweepInterval(first, second, unitAxis, enter, exit, enterAxis);
			}

			bool SweepBoxes(const Box& a, const Box& b, const Vector3& displacement, Contact& contact) {
				float enter = 0.0f;
				float exit = 1.0f;
				Vector3 enterAxis;
				const Vector3 centerDelta = Subtract(b.center, a.center);
				for (int axis = 0; axis < 3; ++axis) if (!SweepBoxAxis(a, b, centerDelta, displacement, a.axes[axis], enter, exit, enterAxis) || !SweepBoxAxis(a, b, centerDelta, displacement, b.axes[axis], enter, exit, enterAxis)) return false;
				for (int axisA = 0; axisA < 3; ++axisA) for (int axisB = 0; axisB < 3; ++axisB) if (!SweepBoxAxis(a, b, centerDelta, displacement, Cross(a.axes[axisA], b.axes[axisB]), enter, exit, enterAxis)) return false;
				if (enterAxis.x == 0.0f && enterAxis.y == 0.0f && enterAxis.z == 0.0f) return false;
				if (enter < 0.0f || enter > 1.0f || exit < 0.0f) return false;
				const Vector3 centerAtImpact = Add(a.center, Scale(displacement, enter));
				contact.time = enter;
				contact.normal = Dot(Subtract(b.center, centerAtImpact), enterAxis) >= 0.0f ? enterAxis : Scale(enterAxis, -1.0f);
				contact.surfaceNormal = Scale(contact.normal, -1.0f);
				contact.hit = true;
				return true;
			}

			void GetWorldTriangle(const Transform& transform, const MeshData& data, const Triangle& source, const Vector3 (&axes)[3], Vector3 (&triangle)[3]) {
				for (int corner = 0; corner < 3; ++corner) triangle[corner] = TransformPoint(transform, axes, data.vertices[source.indices[corner]].position);
			}

			template <typename Test, typename Prefer>
			bool FindMeshContacts(const ColliderRecord& record, const Bounds& queryBounds, const Test& test, const Prefer& prefer, Contact& result) {
				const MeshData& data = *record.data;
				const MeshTree& tree = *record.tree;
				Transform refreshed;
				Vector3 refreshedAxes[3];
				if (record.liveTransform) {
					refreshed = CollisionMeshTransform(*record.object, *record.collider, data);
					GetAxes(refreshed, refreshedAxes);
				}
				const Transform& transform = record.liveTransform ? refreshed : record.transform;
				const auto& axes = record.liveTransform ? refreshedAxes : record.axes;
				const float winding = tree.winding * ((TransformAccess::Scale(transform).x < 0.0f) ^ (TransformAccess::Scale(transform).y < 0.0f) ^ (TransformAccess::Scale(transform).z < 0.0f) ? -1.0f : 1.0f);
				bool found = false;
				Contact best = result;
				QueryTree(tree, transform, queryBounds, axes, [&](std::uint32_t index) {
					Vector3 triangle[3];
					GetWorldTriangle(transform, data, tree.triangles[index], axes, triangle);
					Contact candidate;
					if (test(triangle, winding, tree.closed, candidate) && prefer(candidate, best, found)) {
						best = candidate;
						found = true;
					}
				});
				if (found) result = best;
				return found;
			}

			bool FindCapsuleBoxOverlap(const Box& box, const Capsule& capsule, Contact& result) {
				Vector3 triangles[12][3];
				GetBoxTriangles(box, triangles);
				bool found = false;
				for (const auto& triangle : triangles) {
					Contact contact;
					if (OverlapCapsuleTriangle(capsule, triangle, 1.0f, true, contact) && (!found || contact.penetration < result.penetration)) {
						result = contact;
						found = true;
					}
				}
				return found;
			}

			template <typename Prefer> bool FindCapsuleBoxSweep(const Box& box, const Capsule& capsule, const Vector3& displacement, Contact& result, const Prefer& prefer) {
				Vector3 triangles[12][3];
				GetBoxTriangles(box, triangles);
				const float displacementLength = Length(displacement);
				bool found = false;
				for (const auto& triangle : triangles) {
					Contact contact;
					if (SweepCapsuleTriangle(capsule, triangle, displacement, displacementLength, 1.0f, true, contact) && prefer(contact, result)) {
						result = contact;
						found = true;
					}
				}
				return found;
			}

			bool CapsuleContact(const Capsule& moving, const Capsule& obstacle, const Vector3& displacement, bool sweep, Contact& contact) {
				float time = 0.0f;
				const float radius = moving.radius + obstacle.radius;
				for (int iteration = 0; iteration < (sweep ? 12 : 1); ++iteration) {
					Vector3 first, second;
					const Vector3 offset = Scale(displacement, time);
					ClosestPointsOnSegments(Add(moving.start, offset), Add(moving.end, offset), obstacle.start, obstacle.end, first, second);
					const Vector3 difference = Subtract(second, first);
					const float distance = Length(difference);
					const Vector3 normal = distance > axisEpsilon ? Scale(difference, 1.0f / distance) : Vector3{1.0f, 0.0f, 0.0f};
					if (distance <= radius + (sweep ? skinWidth : 0.0f)) {
						if (sweep && Dot(displacement, normal) <= axisEpsilon) return false;
						contact = {time, std::max(0.0f, radius - distance), normal, Scale(normal, -1.0f), Subtract(second, Scale(normal, obstacle.radius)), true};
						return true;
					}
					if (!sweep) return false;
					const float speed = Dot(displacement, normal);
					if (speed <= axisEpsilon) return false;
					time += (distance - radius - skinWidth) / speed;
					if (time > 1.0f) return false;
				}
				return false;
			}

			template <typename Prefer> bool SphereTrace(const Object* ignoredObject, const Capsule& capsule, const Vector3& displacement, Contact& result, const Prefer& prefer, bool includeBodies = false, const ColliderRecord** hitRecord = nullptr) {
				const Bounds sweptBounds = SweptBounds(capsule, displacement);
				const float displacementLength = Length(displacement);
				auto test = [&](const ColliderRecord& record) {
					if (record.object == ignoredObject) return;
					Contact contact;
					if (record.type == CollisionType::Capsule) {
						if (!CapsuleContact(capsule, record.capsule, displacement, true, contact)) return;
					}
					else if (record.type == CollisionType::Mesh) {
						if (!FindMeshContacts(record, sweptBounds, [&](const Vector3 (&triangle)[3], float winding, bool closed, Contact& candidate) { return SweepCapsuleTriangle(capsule, triangle, displacement, displacementLength, winding, closed, candidate); }, [&](const Contact& candidate, const Contact& best, bool) { return prefer(candidate, best); }, contact)) return;
					}
					else if (!FindCapsuleBoxSweep(record.box, capsule, displacement, contact, prefer)) return;
					if (prefer(contact, result)) {
						result = contact;
						if (hitRecord) *hitRecord = &record;
					}
				};
				ForEachStatic(sweptBounds, test);
				if (includeBodies) for (const auto index : bodyTargets) if (Overlaps(sweptBounds, colliderRecords[index].bounds)) test(colliderRecords[index]);
				return result.hit;
			}

			bool IsWalkable(const PhysicsBody& body, const Contact& contact) {
				return contact.hit && contact.surfaceNormal.z >= body.SlopeCosine();
			}

			bool IsCapsuleFootContact(const Capsule& capsule, const Contact& contact) {
				const float x = contact.point.x - capsule.start.x;
				const float y = contact.point.y - capsule.start.y;
				const float radius = std::max(0.0f, capsule.radius - skinWidth);
				return contact.hit && contact.point.z <= capsule.start.z && x * x + y * y <= radius * radius;
			}

			bool IsCapsuleSupport(const Capsule& capsule, const PhysicsBody& body, const Contact& contact) {
				return IsWalkable(body, contact) && IsCapsuleFootContact(capsule, contact);
			}

			bool PreferCapsuleHit(const Contact& candidate, const Contact& current, const Capsule& capsule, float displacementSquared, const PhysicsBody& body) {
				if (!current.hit) return true;
				if ((candidate.time - current.time) * (candidate.time - current.time) * displacementSquared <= axisEpsilon * axisEpsilon) {
					const bool candidateSupport = IsCapsuleSupport(capsule, body, candidate);
					const bool currentSupport = IsCapsuleSupport(capsule, body, current);
					if (candidateSupport != currentSupport) return candidateSupport;
					if (candidateSupport) return candidate.surfaceNormal.z > current.surfaceNormal.z;
				}
				return candidate.time < current.time;
			}

			bool FindCapsuleFloor(Object& object, Collider& collider, float distance, Contact& result) {
				Capsule capsule = WorldCapsule(object, collider);
				capsule.radius = std::max(axisEpsilon, capsule.radius - skinWidth);
				const PhysicsBody& body = *object.GetComponent<PhysicsBody>();
				const Vector3 displacement{0.0f, 0.0f, -distance};
				const float displacementSquared = Dot(displacement, displacement);
				auto prefer = [&](const Contact& candidate, const Contact& current) { return PreferCapsuleHit(candidate, current, capsule, displacementSquared, body); };
				Contact contact;
				SphereTrace(&object, capsule, displacement, contact, prefer);
				if (IsCapsuleSupport(capsule, body, contact)) {
					result = contact;
					return true;
				}
				const bool blockingFloor = IsCapsuleFootContact(capsule, contact);
				const float shrink = capsule.radius * 0.25f;
				capsule.radius -= shrink;
				capsule.start.z -= shrink;
				capsule.end.z += shrink;
				Contact narrowContact;
				SphereTrace(&object, capsule, displacement, narrowContact, prefer);
				if (!IsCapsuleSupport(capsule, body, narrowContact)) return false;
				if (blockingFloor && std::abs(Dot(Subtract(contact.point, narrowContact.point), narrowContact.surfaceNormal)) > skinWidth) return false;
				result = narrowContact;
				if (blockingFloor) result.time = std::min(result.time, contact.time);
				return true;
			}

			void ReverseContactNormal(Contact& contact);

			bool FindOverlap(const Box& movingBox, const ColliderRecord& obstacle, Contact& contact) {
				if (obstacle.type == CollisionType::Capsule) {
					if (!FindCapsuleBoxOverlap(movingBox, obstacle.capsule, contact)) return false;
					ReverseContactNormal(contact);
					return true;
				}
				if (obstacle.type == CollisionType::Mesh) return FindMeshContacts(obstacle, BoxBounds(movingBox), [&](const Vector3 (&triangle)[3], float winding, bool closed, Contact& candidate) { return OverlapTriangleBox(triangle, movingBox, winding, closed, candidate); }, [](const Contact& candidate, const Contact& best, bool found) { return !found || candidate.penetration < best.penetration; }, contact);
				return OverlapBoxes(movingBox, obstacle.box, contact);
			}

			bool FindOverlap(const Capsule& movingCapsule, const ColliderRecord& obstacle, Contact& contact) {
				if (obstacle.type == CollisionType::Capsule) return CapsuleContact(movingCapsule, obstacle.capsule, {}, false, contact);
				if (obstacle.type == CollisionType::Mesh) return FindMeshContacts(obstacle, CapsuleBounds(movingCapsule), [&](const Vector3 (&triangle)[3], float winding, bool closed, Contact& candidate) { return OverlapCapsuleTriangle(movingCapsule, triangle, winding, closed, candidate); }, [](const Contact& candidate, const Contact& best, bool found) { return !found || candidate.penetration < best.penetration; }, contact);
				return FindCapsuleBoxOverlap(obstacle.box, movingCapsule, contact);
			}

			void ReverseContactNormal(Contact& contact) {
				contact.normal = Scale(contact.normal, -1.0f);
				contact.surfaceNormal = Scale(contact.normal, -1.0f);
			}

			void RemoveIntoSurface(PhysicsBody& body, const Vector3& normal) {
				const float speed = Dot(body.velocity, normal);
				if (speed > 0.0f) body.velocity += Scale(normal, -speed);
			}

			void FlattenHorizontalContact(Contact& contact) {
				const float horizontalLength = std::sqrt(contact.normal.x * contact.normal.x + contact.normal.y * contact.normal.y);
				if (horizontalLength > axisEpsilon) {
					contact.normal = {contact.normal.x / horizontalLength, contact.normal.y / horizontalLength, 0.0f};
					contact.penetration /= horizontalLength;
				}
			}

			void ConstrainCapsuleContact(PhysicsBody& body, Contact& contact, bool allowSlope) {
				if (allowSlope && IsWalkable(body, contact)) return;
				if (contact.surfaceNormal.z >= 0.0f) FlattenHorizontalContact(contact);
			}

			void ConstrainContact(PhysicsBody& body, Contact& contact) {
				if (IsWalkable(body, contact)) {
					if (Dot(body.velocity, contact.surfaceNormal) <= axisEpsilon) body.grounded = true;
					return;
				}
				FlattenHorizontalContact(contact);
			}

			void ResolveOverlaps(Object& object, PhysicsBody& body, Collider& collider) {
				const bool capsule = ColliderType(object, collider) == CollisionType::Capsule;
				Capsule movingCapsule{};
				Box movingBox{};
				if (capsule) movingCapsule = WorldCapsule(object, collider);
				else movingBox = WorldBox(object, collider);
				Bounds movingBounds = capsule ? CapsuleBounds(movingCapsule) : BoxBounds(movingBox);
				for (int iteration = 0; iteration < maxOverlapIterations; ++iteration) {
					bool corrected = false;
					ForEachStatic(movingBounds, [&](const ColliderRecord& record) {
						if (record.object == &object || !Overlaps(movingBounds, record.bounds)) return;
						Contact contact;
						if (!(capsule ? FindOverlap(movingCapsule, record, contact) : FindOverlap(movingBox, record, contact))) return;
						if (capsule) ConstrainCapsuleContact(body, contact, true);
						else ConstrainContact(body, contact);
						MoveObject(object, Scale(contact.normal, -(contact.penetration + skinWidth)));
						if (capsule) { movingCapsule = WorldCapsule(object, collider); movingBounds = CapsuleBounds(movingCapsule); }
						else { movingBox = WorldBox(object, collider); movingBounds = BoxBounds(movingBox); }
						if (!capsule || !IsWalkable(body, contact)) RemoveIntoSurface(body, contact.normal);
						corrected = true;
					});
					if (!corrected) return;
				}
			}

			bool FindEarliestHit(Object& object, Collider& collider, const Vector3& displacement, Contact& result) {
				if (ColliderType(object, collider) == CollisionType::Capsule) return SphereTrace(&object, WorldCapsule(object, collider), displacement, result, EarlierContact{});
				const Box movingBox = WorldBox(object, collider);
				const Bounds sweptBounds = SweptBounds(movingBox, displacement);
				ForEachStatic(sweptBounds, [&](const ColliderRecord& record) {
					if (record.object == &object) return;
					Contact contact;
					if (record.type == CollisionType::Capsule) {
						if (!FindCapsuleBoxSweep(movingBox, record.capsule, Scale(displacement, -1.0f), contact, EarlierContact{})) return;
						ReverseContactNormal(contact);
						contact.point += Scale(displacement, contact.time);
					}
					else if (record.type == CollisionType::Mesh) {
						if (!FindMeshContacts(record, sweptBounds, [&](const Vector3 (&triangle)[3], float winding, bool closed, Contact& candidate) { return SweepTriangleBox(triangle, movingBox, displacement, winding, closed, candidate); }, [](const Contact& candidate, const Contact& best, bool) { return EarlierContact{}(candidate, best); }, contact)) return;
					}
					else if (!SweepBoxes(movingBox, record.box, displacement, contact)) return;
					if (!result.hit || contact.time < result.time) result = contact;
				});
				return result.hit;
			}

			void MoveAndSlide(Object& object, PhysicsBody& body, Collider& collider, float deltaTime) {
				Vector3 remaining = Scale(body.velocity, deltaTime);
				for (int iteration = 0; iteration < maxMoveIterations; ++iteration) {
					const float distance = Length(remaining);
					if (distance < axisEpsilon) return;
					Contact contact;
					if (!FindEarliestHit( object, collider, remaining, contact)) {
						MoveObject(object, remaining);
						return;
					}
					const float safeTime = std::max(0.0f, contact.time - skinWidth / distance);
					MoveObject(object, Scale(remaining, safeTime));
					remaining = Scale(remaining, 1.0f - contact.time);
					ConstrainContact(body, contact);
					const float intoSurface = Dot(remaining, contact.normal);
					if (intoSurface > 0.0f) remaining += Scale(contact.normal, -intoSurface);
					RemoveIntoSurface(body, contact.normal);
					if (body.grounded && body.velocity.z < 0.0f) body.velocity.z = 0.0f;
				}
			}

			bool TryCapsuleTransition(Object& object, PhysicsBody& body, Collider& collider, const Vector3& remaining, const Contact& obstacle, const Contact& support, float riseLimit, bool allowFall) {
				if (riseLimit <= 0.0f || obstacle.point.z > WorldCapsule(object, collider).end.z) return false;
				const Vector3 forward{remaining.x, remaining.y, 0.0f};
				if (Dot(forward, forward) <= axisEpsilon * axisEpsilon) return false;
				const Vector3 original = object.transform.position;
				const Vector3 up{0.0f, 0.0f, riseLimit};
				Contact ceiling;
				float rise = riseLimit;
				if (FindEarliestHit( object, collider, up, ceiling)) rise *= ceiling.time;
				if (rise <= axisEpsilon) return false;
				MoveObject(object, {0.0f, 0.0f, rise});
				Contact ahead;
				if (FindEarliestHit( object, collider, forward, ahead)) {
					object.SetWorldPosition(original);
					return false;
				}
				MoveObject(object, forward);
				const float drop = rise + floorProbeDistance;
				Contact floor;
				if (!FindCapsuleFloor(object, collider, drop, floor)) {
					if (allowFall) {
						body.grounded = false;
						return true;
					}
					object.SetWorldPosition(original);
					return false;
				}
				MoveObject(object, {0.0f, 0.0f, -std::max(0.0f, floor.time * drop - skinWidth)});
				if (object.transform.position.z - original.z > riseLimit + axisEpsilon || floor.point.z - support.point.z > riseLimit + axisEpsilon) {
					object.SetWorldPosition(original);
					return false;
				}
				Contact landing;
				if (!FindCapsuleFloor(object, collider, floorProbeDistance, landing)) {
					object.SetWorldPosition(original);
					return false;
				}
				body.grounded = true;
				return true;
			}

			void MoveCapsuleAndSlide(Object& object, PhysicsBody& body, Collider& collider, Vector3 remaining, const Contact* floor) {
				const bool walking = floor != nullptr;
				Vector3 previousNormal;
				bool hasPreviousNormal = false;
				for (int iteration = 0; iteration < maxMoveIterations; ++iteration) {
					if (Dot(remaining, remaining) < axisEpsilon * axisEpsilon) return;
					Contact contact;
					if (!FindEarliestHit( object, collider, remaining, contact)) {
						MoveObject(object, remaining);
						return;
					}
					MoveObject(object, Scale(remaining, contact.time));
					remaining = Scale(remaining, 1.0f - contact.time);
					const bool walkable = IsWalkable(body, contact);
					if (walking && (!walkable || -contact.normal.z < body.SlopeCosine())) {
						const Capsule capsule = WorldCapsule(object, collider);
						const bool footEdge = contact.point.z <= capsule.start.z && -contact.normal.z >= body.SlopeCosine() && std::abs(Dot(Subtract(contact.point, floor->point), floor->surfaceNormal)) <= skinWidth;
						if (footEdge && TryCapsuleTransition(object, body, collider, remaining, contact, *floor, skinWidth + axisEpsilon * 2.0f, true)) return;
						if (TryCapsuleTransition(object, body, collider, remaining, contact, *floor, body.stepHeight, false)) return;
					}
					const bool descending = remaining.z < 0.0f;
					const bool followSurface = (walkable && (walking || descending)) || (!walkable && contact.surfaceNormal.z > axisEpsilon && descending);
					Contact response = contact;
					if (!followSurface) ConstrainCapsuleContact(body, response, false);
					const float intoSurface = Dot(remaining, response.normal);
					if (intoSurface > 0.0f) remaining += Scale(response.normal, -intoSurface);
					if (hasPreviousNormal && Dot(remaining, previousNormal) > axisEpsilon) {
						const Vector3 crease = Cross(previousNormal, response.normal);
						const float lengthSquared = Dot(crease, crease);
						remaining = lengthSquared > axisEpsilon ? Scale(crease, Dot(remaining, crease) / lengthSquared) : Vector3{};
					}
					previousNormal = response.normal;
					hasPreviousNormal = true;
					if (!walkable && contact.surfaceNormal.z > axisEpsilon && remaining.z > 0.0f) remaining.z = 0.0f;
					if (!followSurface || contact.surfaceNormal.z < 0.0f) RemoveIntoSurface(body, response.normal);
				}
			}

			void SimulateCapsule(Scene& scene, Object& object, PhysicsBody& body, Collider& collider, float deltaTime) {
				ResolveOverlaps( object, body, collider);
				Contact floor;
				const bool walking = body.velocity.z <= 0.0f && FindCapsuleFloor(object, collider, floorProbeDistance, floor);
				body.grounded = walking;
				Vector3 displacement;
				if (walking) {
					if (body.velocity.z < 0.0f) body.velocity.z = 0.0f;
					displacement = {body.velocity.x * deltaTime, body.velocity.y * deltaTime, 0.0f};
				}
				else {
					if (body.useGravity) body.velocity += scene.gravity * deltaTime;
					displacement = Scale(body.velocity, deltaTime);
				}
				MoveCapsuleAndSlide(object, body, collider, displacement, walking ? &floor : nullptr);
				if (body.velocity.z <= 0.0f) {
					Contact nextFloor;
					const float snapDistance = walking ? std::max(floorProbeDistance, body.stepHeight) : floorProbeDistance;
					if (FindCapsuleFloor(object, collider, snapDistance, nextFloor)) {
						MoveObject(object, {0.0f, 0.0f, -std::max(0.0f, nextFloor.time * snapDistance - skinWidth)});
						body.grounded = true;
						body.velocity.z = 0.0f;
					}
					else body.grounded = false;
				}
				else body.grounded = false;
			}

			void ResolveDynamicPairs() {
				for (std::size_t i = 0; i < dynamicPrimitives.size(); ++i) {
					const auto& a = colliderRecords[dynamicPrimitives[i]];
					for (std::size_t j = i + 1; j < dynamicPrimitives.size(); ++j) {
						const auto& b = colliderRecords[dynamicPrimitives[j]];
						const Capsule capsuleA = a.type == CollisionType::Capsule ? WorldCapsule(*a.object, *a.collider) : Capsule{};
						const Capsule capsuleB = b.type == CollisionType::Capsule ? WorldCapsule(*b.object, *b.collider) : Capsule{};
						const Box boxA = a.type == CollisionType::Cube ? WorldBox(*a.object, *a.collider) : Box{};
						const Box boxB = b.type == CollisionType::Cube ? WorldBox(*b.object, *b.collider) : Box{};
						const Bounds first = a.type == CollisionType::Capsule ? CapsuleBounds(capsuleA) : BoxBounds(boxA);
						const Bounds second = b.type == CollisionType::Capsule ? CapsuleBounds(capsuleB) : BoxBounds(boxB);
						if (!Overlaps(first, second)) continue;
						Contact contact;
						bool overlaps;
						if (a.type == CollisionType::Capsule) overlaps = b.type == CollisionType::Capsule ? CapsuleContact(capsuleA, capsuleB, {}, false, contact) : FindCapsuleBoxOverlap(boxB, capsuleA, contact);
						else if (b.type == CollisionType::Capsule) {
							overlaps = FindCapsuleBoxOverlap(boxA, capsuleB, contact);
							if (overlaps) ReverseContactNormal(contact);
						}
						else overlaps = OverlapBoxes(boxA, boxB, contact);
						if (!overlaps) continue;
						MoveObject(*a.object, Scale(contact.normal, -contact.penetration * 0.5f));
						MoveObject(*b.object, Scale(contact.normal, contact.penetration * 0.5f));
						RemoveIntoSurface(*a.body, contact.normal);
						RemoveIntoSurface(*b.body, Scale(contact.normal, -1.0f));
					}
				}
			}

		}

		bool SphereTrace(Scene& scene, const Transform& start, const Vector3& end, const Vector3& size, const Object* ignoredObject, RaycastHit& hit) {
			hit = {};
			const Vector3 displacement = Math::Subtract(end, start.position);
			const float distance = Math::Length(displacement);
			if (!std::isfinite(distance) || distance <= axisEpsilon || !std::isfinite(size.x) || !std::isfinite(size.y) || !std::isfinite(size.z) || size.x <= 0.0f || size.y <= 0.0f || size.z <= 0.0f) return false;
			if (collidersStale) SyncColliders(scene);
			Contact contact;
			const ColliderRecord* record = nullptr;
			if (!SphereTrace(ignoredObject, CapsuleFromPose(start, size), displacement, contact, EarlierContact{}, true, &record)) return false;
			hit = {record->object, record->collider, contact.point, contact.surfaceNormal, contact.time * distance};
			return true;
		}

		bool Raycast(Scene& scene, const Vector3& origin, const Vector3& direction, float maxDistance, RaycastHit& hit, const Object* ignoredObject = nullptr);

		bool Raycast(Scene& scene, const Ray& ray, float maxDistance, RaycastHit& hit, const Object* ignoredObject = nullptr) { return Raycast(scene, ray.origin, ray.direction, maxDistance, hit, ignoredObject); }

		bool Raycast(Scene& scene, const Vector3& origin, const Vector3& direction, float maxDistance, RaycastHit& hit, const Object* ignoredObject) {
			hit = {};
			const float length = Length(direction);
			if (!std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z) || !std::isfinite(length) || length <= axisEpsilon || !std::isfinite(maxDistance) || maxDistance <= 0.0f) return false;
			const Vector3 ray = Scale(direction, 1.0f / length);
			float closest = maxDistance;
			const RaySlabs worldSlabs(origin, ray);
			if (collidersStale) SyncColliders(scene);
			for (const auto& record : colliderRecords) {
				Object* object = record.object;
				Collider* collider = record.collider;
				if (object == ignoredObject) continue;
				if (RayBounds(record.bounds, worldSlabs, closest) < 0.0f) continue;
				float distance = closest;
				Vector3 normal;
				bool found = false;
				if (record.type == CollisionType::Mesh) {
					const MeshTree& tree = *record.tree;
					const Transform& transform = record.transform;
					if (tree.nodes.empty() || std::abs(TransformAccess::Scale(transform).x) < axisEpsilon || std::abs(TransformAccess::Scale(transform).y) < axisEpsilon || std::abs(TransformAccess::Scale(transform).z) < axisEpsilon) continue;
					const Vector3 offset = Subtract(origin, transform.position);
					const Vector3 localOrigin{Dot(offset, record.axes[0]) / TransformAccess::Scale(transform).x, Dot(offset, record.axes[1]) / TransformAccess::Scale(transform).y, Dot(offset, record.axes[2]) / TransformAccess::Scale(transform).z};
					const Vector3 localRay{Dot(ray, record.axes[0]) / TransformAccess::Scale(transform).x, Dot(ray, record.axes[1]) / TransformAccess::Scale(transform).y, Dot(ray, record.axes[2]) / TransformAccess::Scale(transform).z};
					const RaySlabs localSlabs(localOrigin, localRay);
					found = RayBounds(tree.nodes[0].bounds, localSlabs, distance) >= 0.0f && RayNode(tree, *record.data, 0, localOrigin, localRay, localSlabs, Length(localRay), distance, normal);
					if (found) {
						normal = TransformNormal(NormalMatrix(transform, record.axes), normal);
						if (Dot(normal, ray) > 0.0f) normal = Scale(normal, -1.0f);
					}
				}
				else if (record.type == CollisionType::Capsule) {
					const Capsule capsule = record.capsule;
					const Vector3 segment = Subtract(capsule.end, capsule.start);
					const Vector3 offset = Subtract(origin, capsule.start);
					const float segmentLength = Dot(segment, segment);
					const float projection = segmentLength > 0.0f ? std::clamp(Dot(offset, segment) / segmentLength, 0.0f, 1.0f) : 0.0f;
					const Vector3 separation = Subtract(offset, Scale(segment, projection));
					if (Dot(separation, separation) < capsule.radius * capsule.radius) continue;
					auto accept = [&](float candidate) {
						if (candidate < 0.0f || candidate > distance) return;
						const Vector3 point = Add(offset, Scale(ray, candidate));
						const float along = segmentLength > 0.0f ? std::clamp(Dot(point, segment) / segmentLength, 0.0f, 1.0f) : 0.0f;
						normal = Subtract(point, Scale(segment, along));
						const float normalLength = Length(normal);
						if (normalLength <= axisEpsilon) return;
						normal = Scale(normal, 1.0f / normalLength);
						distance = candidate;
						found = true;
					};
					const float alongRay = Dot(segment, ray);
					const float alongOrigin = Dot(segment, offset);
					const float a = segmentLength - alongRay * alongRay;
					const float b = segmentLength * Dot(offset, ray) - alongOrigin * alongRay;
					const float c = segmentLength * (Dot(offset, offset) - capsule.radius * capsule.radius) - alongOrigin * alongOrigin;
					const float discriminant = b * b - a * c;
					if (a > axisEpsilon * segmentLength && discriminant >= 0.0f) {
						const float candidate = (-b - std::sqrt(discriminant)) / a;
						const float along = alongOrigin + candidate * alongRay;
						if (along >= 0.0f && along <= segmentLength) accept(candidate);
					}
					for (const auto& center : {capsule.start, capsule.end}) {
						const Vector3 sphereOffset = Subtract(origin, center);
						const float sphereB = Dot(sphereOffset, ray);
						const float sphereDiscriminant = sphereB * sphereB - Dot(sphereOffset, sphereOffset) + capsule.radius * capsule.radius;
						if (sphereDiscriminant >= 0.0f) accept(-sphereB - std::sqrt(sphereDiscriminant));
					}
				}
				else {
					const Box box = record.box;
					const Vector3 offset = Subtract(origin, box.center);
					float enter = -std::numeric_limits<float>::infinity();
					float exit = closest;
					bool intersects = true;
					for (int axis = 0; axis < 3; ++axis) {
						const float position = Dot(offset, box.axes[axis]);
						const float velocity = Dot(ray, box.axes[axis]);
						if (std::abs(velocity) <= axisEpsilon) {
							if (std::abs(position) > box.halfSize[axis]) { intersects = false; break; }
							continue;
						}
						float near = (-box.halfSize[axis] - position) / velocity;
						float far = (box.halfSize[axis] - position) / velocity;
						if (near > far) std::swap(near, far);
						if (near > enter) {
							enter = near;
							normal = Scale(box.axes[axis], velocity > 0.0f ? -1.0f : 1.0f);
						}
						exit = std::min(exit, far);
						if (enter > exit) { intersects = false; break; }
					}
					found = intersects && enter >= 0.0f && enter <= closest;
					distance = enter;
				}
				if (found) {
					closest = distance;
					hit = {object, collider, Add(origin, Scale(ray, distance)), normal, distance};
				}
			}
			return hit.collider != nullptr;
		}

		void Initialize(Scene& scene) {
			SyncColliders(scene);
			for (const auto& record : colliderRecords) {
				if (record.type == CollisionType::Mesh) GetTree(*record.data, record.ownerMesh);
			}
		}

		void MarkStale() { collidersStale = true; }

		void Simulate(Scene& scene, float deltaTime) {
			SyncColliders(scene);
			for (const auto& record : bodyRecords) {
				Object& object = *record.object;
				PhysicsBody& body = *record.body;
				body.previousPosition = object.transform.position;
				if (record.collider && ColliderType(object, *record.collider) == CollisionType::Capsule) SimulateCapsule(scene, object, body, *record.collider, deltaTime);
				else {
					body.grounded = false;
					if (body.useGravity) body.velocity += scene.gravity * deltaTime;
					if (record.collider) {
						ResolveOverlaps( object, body, *record.collider);
						MoveAndSlide( object, body, *record.collider, deltaTime);
					}
					else MoveObject(object, body.velocity * deltaTime);
				}
				if (body.grounded && body.velocity.z < 0.0f) body.velocity.z = 0.0f;
			}
			ResolveDynamicPairs();
			collidersStale = true;
		}

		static void FillColliderDebugLines(Scene& scene, std::vector<Vector3>& lines) {
			if (collidersStale) SyncColliders(scene);
			lines.clear();
			constexpr int segments = 16;
			constexpr float pi = 3.14159265358979323846f;
			static const auto phases = [] {
				std::array<std::array<float, 2>, segments> values;
				for (int index = 0; index < segments; ++index) {
					const float phase = index * 2.0f * pi / segments;
					values[index] = {std::cos(phase), std::sin(phase)};
				}
				return values;
			}();
			static const auto rings = [] {
				std::array<std::array<float, 2>, 10> values;
				for (int ring = 0; ring <= 9; ++ring) {
					const float angle = (ring <= 4 ? ring - 4 : ring - 5) * pi / 8.0f;
					values[ring] = {std::cos(angle), std::sin(angle)};
				}
				return values;
			}();
			auto line = [&](const Vector3& a, const Vector3& b) { lines.push_back(a); lines.push_back(b); };
			for (const auto& record : colliderRecords) {
				if (record.type == CollisionType::Cube) {
					Vector3 corners[8];
					GetBoxCorners(record.box, corners);
					for (int index = 0; index < 8; ++index) for (int axis = 0; axis < 3; ++axis) if (!(index & (1 << axis))) line(corners[index], corners[index | (1 << axis)]);
				}
				else if (record.type == CollisionType::Capsule) {
					const Capsule& capsule = record.capsule;
					const Vector3 direction = Length(Subtract(capsule.end, capsule.start)) > axisEpsilon ? Normalize(Subtract(capsule.end, capsule.start)) : Vector3{0.0f, 0.0f, 1.0f};
					const Vector3 right = Normalize(Cross(direction, std::abs(direction.z) < 0.9f ? Vector3{0.0f, 0.0f, 1.0f} : Vector3{0.0f, 1.0f, 0.0f}));
					const Vector3 forward = Cross(direction, right);
					std::array<Vector3, segments> previous{};
					for (int ring = 0; ring <= 9; ++ring) {
						const Vector3 center = ring <= 4 ? capsule.start : capsule.end;
						const Vector3 ringCenter = Add(center, Scale(direction, rings[ring][1] * capsule.radius));
						const float radius = rings[ring][0] * capsule.radius;
						std::array<Vector3, segments> current{};
						for (int index = 0; index < segments; ++index) {
							current[index] = Add(ringCenter, Add(Scale(right, phases[index][0] * radius), Scale(forward, phases[index][1] * radius)));
							if (ring && index % 4 == 0) line(previous[index], current[index]);
						}
						for (int index = 0; index < segments; ++index) line(current[index], current[(index + 1) % segments]);
						previous = current;
					}
				}
				else if (record.type == CollisionType::Mesh) {
					const auto& data = *record.data;
					const Matrix4 model = Model(record.transform, record.axes);
					MeshTree& tree = *record.tree;
					if (!tree.debugReady) {
						tree.debugEdges.clear();
						std::unordered_set<std::uint64_t> edges;
						for (std::size_t index = 0; index + 2 < data.indices.size(); index += 3) {
							for (int edge = 0; edge < 3; ++edge) {
								const std::uint32_t a = data.indices[index + edge], b = data.indices[index + (edge + 1) % 3];
								if (a >= data.vertices.size() || b >= data.vertices.size()) continue;
								const std::uint64_t key = (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
								if (edges.insert(key).second) tree.debugEdges.emplace_back(a, b);
							}
						}
						tree.debugReady = true;
					}
					tree.debugPositions.resize(data.vertices.size());
					tree.debugPositionReady.assign(data.vertices.size(), 0);
					auto position = [&](std::uint32_t index) -> const Vector3& {
						if (!tree.debugPositionReady[index]) {
							tree.debugPositions[index] = TransformPoint(model, data.vertices[index].position);
							tree.debugPositionReady[index] = 1;
						}
						return tree.debugPositions[index];
					};
					for (const auto& edge : tree.debugEdges) line(position(edge.first), position(edge.second));
				}
			}
		}

		std::vector<Vector3> ColliderDebugLines(Scene& scene) {
			std::vector<Vector3> lines;
			FillColliderDebugLines(scene, lines);
			return lines;
		}

		static const std::vector<Vector3>& PreparedColliderDebugLines(Scene& scene) {
			FillColliderDebugLines(scene, retainedDebugLines);
			return retainedDebugLines;
		}

		void Shutdown() {
			std::vector<ColliderRecord>().swap(colliderRecords);
			std::vector<std::size_t>().swap(staticTargets);
			std::vector<std::size_t>().swap(dynamicPrimitives);
			std::vector<std::size_t>().swap(bodyTargets);
			std::vector<std::size_t>().swap(largeTargets);
			std::vector<std::uint32_t>().swap(queryVisits);
			decltype(staticGrid)().swap(staticGrid);
			collidersStale = true;
			std::vector<BodyRecord>().swap(bodyRecords);
			std::vector<Vector3>().swap(retainedDebugLines);
			decltype(meshBounds)().swap(meshBounds);
			decltype(meshTrees)().swap(meshTrees);
			cacheGeneration = 0;
		}
	}
}
