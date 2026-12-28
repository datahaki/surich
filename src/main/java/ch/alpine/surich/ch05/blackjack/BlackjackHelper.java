// code by jph
package ch.alpine.surich.ch05.blackjack;

import java.awt.Dimension;
import java.util.List;
import java.util.Objects;

import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.util.gfx.StateRasters;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.chq.AffineVectorQ;
import ch.alpine.tensor.col.ColorDataGradients;
import ch.alpine.tensor.img.Raster;
import ch.alpine.tensor.red.FirstPosition;

enum BlackjackHelper {
  ;
  // TODO magnify irregular
  public static Tensor render(Blackjack blackjack, Policy policy) {
    BlackjackRaster blackjackRaster = new BlackjackRaster(blackjack);
    Dimension dimension = blackjackRaster.dimensionStateRaster();
    Tensor tensor = Array.of(_ -> DoubleScalar.INDETERMINATE, dimension.height, dimension.width);
    for (Tensor state : blackjack.allStates()) {
      List<Integer> point = blackjackRaster.point(state);
      if (Objects.nonNull(point)) {
        Tensor pdf = policy.pdf(state);
        AffineVectorQ.INSTANCE.require(pdf);
        Tensor actions = blackjack.actions(state);
        Tensor action = RealScalar.ZERO;
        int index = FirstPosition.of(actions, action).getAsInt();
        tensor.set(pdf.get(index), point.get(0), point.get(1));
      }
    }
    return Raster.of(tensor, ColorDataGradients.CLASSIC);
  }

  public static Tensor render(Blackjack blackjack, DiscreteQsa qsa) {
    return StateRasters.vs_rescale(new BlackjackRaster(blackjack), qsa);
  }

  public static Tensor joinAll(Blackjack blackjack, DiscreteQsa qsa) {
    Tensor im1 = render(blackjack, qsa);
    Policy policy = PolicyType.GREEDY.bestEquiprobable(blackjack, qsa, null);
    Tensor im2 = render(blackjack, policy);
    List<Integer> list = Dimensions.of(im1);
    list.set(1, 2);
    return Join.of(1, im1, Array.zeros(list), im2);
  }
}
