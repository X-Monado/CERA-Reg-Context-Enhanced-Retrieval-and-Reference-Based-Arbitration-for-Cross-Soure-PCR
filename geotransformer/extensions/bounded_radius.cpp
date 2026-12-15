// Optional bounded CPU neighborhood search for full Cross3DReg replay.
#include <cstdint>
#include <limits>
#include "geotransformer/extensions/cpu/radius_neighbors/radius_neighbors_cpu.h"

extern "C" int bounded_neighbors_parallel(
    int workers,
    const PointXYZ* queries, const PointXYZ* support,
    const int64_t* query_lengths, const int64_t* support_lengths,
    int batches, int64_t support_total, float radius, int limit, int64_t* output) {
  const float radius_squared = radius * radius;
  const auto sentinel = support_total;
  std::size_t q_offset = 0;
  std::size_t s_offset = 0;
  int maximum = 0;

  for (int batch = 0; batch < batches; ++batch) {
    PointCloud cloud;
    const auto count = support_lengths[batch];
    cloud.pts.assign(support + s_offset, support + s_offset + count);
    my_kd_tree_t tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
    tree.buildIndex();
    #pragma omp parallel num_threads(workers) reduction(max:maximum) if(workers > 1 && query_lengths[batch] > 512)
    {
  std::vector<std::size_t> nearest(limit + 1);
  std::vector<float> distances(limit + 1);
  std::vector<std::pair<std::size_t, float>> tied_neighbors;
    #pragma omp for schedule(static)
    for (int64_t row = 0; row < query_lengths[batch]; ++row) {
      auto& point = queries[q_offset + row];
      float query[3] = {point.x, point.y, point.z};
      auto* pos = output + (q_offset + row) * limit;
      // Use the known radius before the kNN buffer fills. This avoids
      // exploring distant branches in sparsely populated neighborhoods.
      nanoflann::KNNResultSet<float> result(limit + 1);
      result.init(nearest.data(), distances.data());
      distances[limit] = radius_squared;
      tree.findNeighbors(result, query, nanoflann::SearchParams());
      const auto found = result.size();
      int used = 0;
      bool tied = false;
      while (used < limit && used < found && distances[used] < radius_squared) {
        if (used + 1 < found && distances[used] == distances[used + 1]) {
          tied = true;
          break;
        }
        pos[used] = s_offset + nearest[used];
        ++used;
      }
      // The legacy full sort has unspecified ordering for equal distances.
      // Replay that exact sort whenever a selected position may be tied.
      if (tied) {
        nanoflann::SearchParams params;
        params.sorted = true;
        tree.radiusSearch(query, radius_squared, tied_neighbors, params);
        used = std::min<std::size_t>(limit, tied_neighbors.size());
        for (int j = 0; j < used; ++j) {
          pos[j] = s_offset + tied_neighbors[j].first;
        }
      }
      std::fill(pos + used, pos + limit, sentinel);
      maximum = std::max(maximum, used);
    }
    }
    q_offset += query_lengths[batch];
    s_offset += count;
  }
  return maximum;
}

extern "C" int bounded_neighbors(
    const PointXYZ* queries, const PointXYZ* support,
    const int64_t* query_lengths, const int64_t* support_lengths,
    int batches, int64_t support_total, float radius, int limit, int64_t* output) {
    return bounded_neighbors_parallel(1, queries, support, query_lengths, support_lengths,
                                      batches, support_total, radius, limit, output);
}
