/**
 * @file collision_fcl_mesh_shape_distance_unit.cpp
 * @brief Distance and nearest points between a mesh and a primitive shape, apart and overlapping
 *
 * @copyright Copyright (c) 2026, Parth Tomar
 *
 * @par License
 * Software License Agreement (Apache License)
 * @par
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * @par
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <tesseract/common/macros.h>
TESSERACT_COMMON_IGNORE_WARNINGS_PUSH
#include <gtest/gtest.h>
#include <string>
#include <tuple>
TESSERACT_COMMON_IGNORE_WARNINGS_POP

#include <tesseract/collision/fcl/fcl_discrete_managers.h>
#include <tesseract/geometry/geometries.h>

using namespace tesseract::collision;
using tesseract::common::LinkId;

namespace
{
constexpr double HALF_HEIGHT = 0.25;

struct NamedShape
{
  std::string name;
  CollisionShapePtr shape;
};

/// Shapes that reach HALF_HEIGHT below their origin
std::vector<NamedShape> makeShapes()
{
  return { { "Sphere", std::make_shared<tesseract::geometry::Sphere>(HALF_HEIGHT) },
           { "Box", std::make_shared<tesseract::geometry::Box>(0.5, 0.5, 2 * HALF_HEIGHT) },
           { "Cylinder", std::make_shared<tesseract::geometry::Cylinder>(0.2, 2 * HALF_HEIGHT) },
           { "Capsule", std::make_shared<tesseract::geometry::Capsule>(0.05, 2 * HALF_HEIGHT - 0.1) },
           { "Cone", std::make_shared<tesseract::geometry::Cone>(0.2, 2 * HALF_HEIGHT) } };
}

/// One triangle in the plane z = 0
CollisionShapePtr makeTriangle()
{
  auto vertices = std::make_shared<tesseract::common::VectorVector3d>();
  vertices->emplace_back(-1, -1, 0);
  vertices->emplace_back(1, -1, 0);
  vertices->emplace_back(0, 1, 0);
  auto faces = std::make_shared<Eigen::VectorXi>(4);
  *faces << 3, 0, 1, 2;
  return std::make_shared<tesseract::geometry::Mesh>(vertices, faces);
}

/// The parameters are the shape, and whether the mesh is on "link_a" with the shape on "link_b" or the other way round.
class FCLMeshShapeDistanceUnit : public testing::TestWithParam<std::tuple<NamedShape, bool>>
{
protected:
  std::string mesh_link{ std::get<1>(GetParam()) ? "link_a" : "link_b" };
  std::string shape_link{ std::get<1>(GetParam()) ? "link_b" : "link_a" };

  // Neither link is at the origin, and each geometry has an offset in its link
  Eigen::Isometry3d mesh_link_pose{ Eigen::Translation3d(1, 2, 3) *
                                    Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized()) };
  Eigen::Isometry3d mesh_offset{ Eigen::Translation3d(0.3, -0.2, 0.1) *
                                 Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()) };
  Eigen::Isometry3d shape_offset{ Eigen::Translation3d(-0.1, 0.4, 0.2) *
                                  Eigen::AngleAxisd(-0.5, Eigen::Vector3d::UnitY()) };

  /// World pose of the mesh
  Eigen::Isometry3d meshPose() const { return mesh_link_pose * mesh_offset; }

  /// The contact with the origin of the shape at @p height above the middle of the triangle
  ContactResultVector check(double height, double margin) const
  {
    FCLDiscreteBVHManager manager;
    manager.addCollisionObject(mesh_link, 0, { makeTriangle() }, { mesh_offset });
    manager.addCollisionObject(shape_link, 0, { std::get<0>(GetParam()).shape }, { shape_offset });
    manager.setActiveCollisionObjects(std::vector<LinkId>{ mesh_link, shape_link });
    manager.setDefaultCollisionMargin(margin);
    manager.setCollisionObjectsTransform(mesh_link, mesh_link_pose);
    manager.setCollisionObjectsTransform(shape_link, shapeLinkPose(height));

    ContactResultMap results;
    manager.contactTest(results, ContactRequest(ContactTestType::CLOSEST));
    ContactResultVector contacts;
    results.flattenMoveResults(contacts);
    return contacts;
  }

  Eigen::Isometry3d shapeLinkPose(double height) const
  {
    return meshPose() * Eigen::Translation3d(0, 0, height) * shape_offset.inverse();
  }
};
}  // namespace

TEST_P(FCLMeshShapeDistanceUnit, Separated)  // NOLINT
{
  constexpr double GAP = 0.5;
  const ContactResultVector contacts = check(HALF_HEIGHT + GAP, 1);
  ASSERT_EQ(contacts.size(), 1);
  const ContactResult& contact = contacts.front();
  const std::size_t mesh = (contact.link_ids[0] == LinkId(mesh_link)) ? 0 : 1;

  EXPECT_NEAR(contact.distance, GAP, 1e-4);

  // The distance is between the two points, one in the plane of the triangle and one on the bottom of the shape
  const Eigen::Vector3d on_mesh = meshPose().inverse() * contact.nearest_points[mesh];
  const Eigen::Vector3d on_shape = meshPose().inverse() * contact.nearest_points[1 - mesh];
  EXPECT_NEAR(on_mesh.z(), 0, 1e-3);
  EXPECT_NEAR(on_shape.z(), GAP, 1e-3);
  EXPECT_NEAR((on_shape - on_mesh).norm(), GAP, 1e-3);
  EXPECT_LT(on_mesh.head<2>().norm(), 0.5);

  // The local points are the same points in the frames of the links
  EXPECT_TRUE((mesh_link_pose * contact.nearest_points_local[mesh]).isApprox(contact.nearest_points[mesh], 1e-6));
  EXPECT_TRUE((shapeLinkPose(HALF_HEIGHT + GAP) * contact.nearest_points_local[1 - mesh])
                  .isApprox(contact.nearest_points[1 - mesh], 1e-6));

  // From the first link to the second
  const Eigen::Vector3d up = meshPose().linear().col(2);
  EXPECT_NEAR(contact.normal.dot(up), (mesh == 0) ? 1 : -1, 1e-3);
}

TEST_P(FCLMeshShapeDistanceUnit, Overlapping)  // NOLINT
{
  constexpr double DEPTH = 0.02;
  // With a margin the manager asks FCL for the distance, and without one for the collision
  for (const double margin : { 0.1, 0.0 })
  {
    SCOPED_TRACE("margin " + std::to_string(margin));
    const ContactResultVector contacts = check(HALF_HEIGHT - DEPTH, margin);
    EXPECT_EQ(contacts.size(), 1);
    for (const ContactResult& contact : contacts)
    {
      EXPECT_NEAR(contact.distance, -DEPTH, 1e-3);
      for (const Eigen::Vector3d& point : contact.nearest_points)
        EXPECT_LT((meshPose().inverse() * point).norm(), 0.5);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes,
                         FCLMeshShapeDistanceUnit,
                         testing::Combine(testing::ValuesIn(makeShapes()), testing::Bool()),
                         [](const testing::TestParamInfo<std::tuple<NamedShape, bool>>& info) {
                           return std::get<0>(info.param).name + (std::get<1>(info.param) ? "MeshLinkA" : "MeshLinkB");
                         });

int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);

  return RUN_ALL_TESTS();
}
