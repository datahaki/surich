// code by jph
package ch.alpine.surich.d.prison;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

/** Julian's idea: Prisoners' Dilemma */
enum Arena {
  ;
  /** rewards average at 2 */
  static final Tensor R0 = Tensors.matrixInt(new int[][] { //
      { -1, 2 }, //
      { -2, 1 } }).multiply(Rational.HALF);
}
