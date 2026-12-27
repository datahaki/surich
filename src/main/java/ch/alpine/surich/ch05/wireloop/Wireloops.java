// code by jph
package ch.alpine.surich.ch05.wireloop;

import ch.alpine.subare.mod.RewardInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

public enum Wireloops {
  ;
  public static final Wireloop WIRE5_FREES = WireloopHelper.create("wire5", Wireloops::id_x, Wireloops.freeSteps());
  public static final Wireloop WIRE5_CONST = WireloopHelper.create("wire5", Wireloops::id_x, Wireloops.constantCost());

  /** steps don't cost anything
   * 
   * @return constant zero */
  public static RewardInterface freeSteps() {
    return (_, _, _) -> RealScalar.ZERO;
  }

  /** steps are more expensive than reward along x
   * 
   * @return constant zero */
  public static RewardInterface constantCost() {
    return (_, _, _) -> RealScalar.of(-1.4); // -1.2
  }

  public static Scalar id_x(Tensor state) {
    return state.Get(0);
  }
}
