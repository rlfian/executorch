/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch::executor::native {

// nonzero.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
// cppcheck-suppress unusedFunction
at::Tensor& nonzero_out(const at::Tensor& self, at::Tensor& out) {
  // ATen stores columns if it has to resize out. Some older programs declare
  // columns too, all others declare rows.
  if (out.strides().equals({self.dim(), 1})) {
    out.resize_({at::count_nonzero(self).item<int64_t>(), self.dim()});
  }
  return at::nonzero_outf(self, out);
}

} // namespace torch::executor::native
