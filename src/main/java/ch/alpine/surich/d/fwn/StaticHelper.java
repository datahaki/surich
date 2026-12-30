// code by jph
package ch.alpine.surich.d.fwn;

import java.util.stream.IntStream;

import ch.alpine.extern.Integers;
import ch.alpine.tensor.alg.TensorComparator;
import ch.alpine.tensor.api.TensorUnaryOperator;
import ch.alpine.tensor.grp.Cycles;
import ch.alpine.tensor.grp.PermutationCycles;
import ch.alpine.tensor.grp.PermutationGroup;

enum StaticHelper {
  ;
  public static TensorUnaryOperator min(int n) {
    int[] mirror = IntStream.range(0, n).map(i -> n - i - 1).toArray();
    Cycles cycles = PermutationCycles.of(mirror);
    PermutationGroup permutationGroup = PermutationGroup.of(cycles);
    Integers.requireEquals(permutationGroup.order(), 2);
    return permutationGroup.minimum(n, TensorComparator.INSTANCE);
  }
}
