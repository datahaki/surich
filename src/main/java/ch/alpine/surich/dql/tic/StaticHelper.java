// code by jph
package ch.alpine.surich.dql.tic;

import ch.alpine.tensor.alg.TensorComparator;
import ch.alpine.tensor.num.PermutationCycles;
import ch.alpine.tensor.num.PermutationGroup;
import ch.alpine.tensor.num.PermutationGroup.Permutation;

enum StaticHelper {
  ;
  private static final int[] ROTATE = { 2, 5, 8, 1, 4, 7, 0, 3, 6 };
  private static final int[] MIRROR = { 2, 1, 0, 5, 4, 3, 8, 7, 6 };
  public static final PermutationGroup PERMUTATION_GROUP = PermutationGroup.of( //
      PermutationCycles.of(ROTATE), //
      PermutationCycles.of(MIRROR));
  public static final Permutation PERMUTATION = //
      PERMUTATION_GROUP.new Permutation(9, TensorComparator.INSTANCE);
}
