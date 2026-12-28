// code by jph
package ch.alpine.surich.dql.tic;

import ch.alpine.extern.Cache;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.TensorComparator;
import ch.alpine.tensor.api.TensorUnaryOperator;
import ch.alpine.tensor.num.PermutationCycles;
import ch.alpine.tensor.num.PermutationGroup;

enum StaticHelper {
  INSTANCE;

  private static final int[] ROTATE = { 2, 5, 8, 1, 4, 7, 0, 3, 6 };
  private static final int[] MIRROR = { 2, 1, 0, 5, 4, 3, 8, 7, 6 };
  private static final PermutationGroup PERMUTATION_GROUP = PermutationGroup.of( //
      PermutationCycles.of(ROTATE), //
      PermutationCycles.of(MIRROR));
  private static final TensorUnaryOperator OPERATOR = //
      PERMUTATION_GROUP.minimum(9, TensorComparator.INSTANCE);
  public static final Cache<Tensor, Tensor> MIN = Cache.of(OPERATOR, 20000); // 19683
}
