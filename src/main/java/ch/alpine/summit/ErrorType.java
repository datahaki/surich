// code by jph
package ch.alpine.summit;

import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.MeanAbsoluteError;
import ch.alpine.subnet.los.SquaredErrorLoss;

public enum ErrorType {
  SQUARED(SquaredErrorLoss.INSTANCE),
  MEAN_ABSOLUTE(MeanAbsoluteError.INSTANCE);

  public final LossFunction lossFunction;

  ErrorType(LossFunction lossFunction) {
    this.lossFunction = lossFunction;
  }
}
