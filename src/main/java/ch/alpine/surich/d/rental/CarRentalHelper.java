// code by jph
package ch.alpine.surich.d.rental;

import java.util.List;

import ch.alpine.subare.pol.Policies;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.alg.Rescale;
import ch.alpine.tensor.col.ColorDataGradients;
import ch.alpine.tensor.img.Raster;

enum CarRentalHelper {
  ;
  public static Tensor render(CarRental carRental, DiscreteVs vs) {
    // TODO use createRaster
    final Tensor tensor = Array.of(_ -> DoubleScalar.INDETERMINATE, 21, 21);
    DiscreteVs scaled = vs.create(Rescale.of(vs.values()).stream());
    for (Tensor state : carRental.allStates()) {
      Scalar sca = scaled.value(state);
      int x = Scalars.intValueExact(state.Get(0));
      int y = Scalars.intValueExact(state.Get(1));
      tensor.set(sca, x, y);
    }
    return Raster.of(tensor, ColorDataGradients.CLASSIC);
  }

  public static Tensor render(CarRental carRental, Policy policy) {
    final Tensor tensor = Array.of(_ -> DoubleScalar.INDETERMINATE, 21, 21);
    for (Tensor state : carRental.allStates()) {
      Tensor action = Policies.sample(policy, state);
      int x = Scalars.intValueExact(state.Get(0));
      int y = Scalars.intValueExact(state.Get(1));
      Scalar sca = RealScalar.of(5).add(action).divide(RealScalar.of(10));
      tensor.set(sca, x, y);
    }
    return Raster.of(tensor, ColorDataGradients.CLASSIC);
  }

  public static Tensor joinAll(CarRental carRental, DiscreteVs vs) {
    Tensor im1 = render(carRental, vs);
    Policy pi = PolicyType.GREEDY.bestEquiprobable(carRental, vs, null);
    Tensor im2 = render(carRental, pi);
    List<Integer> list = Dimensions.of(im1);
    list.set(0, 4 * 2);
    return Join.of(0, im1, Array.zeros(list), im2);
  }
}
