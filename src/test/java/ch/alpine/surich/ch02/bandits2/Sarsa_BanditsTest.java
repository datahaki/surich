// code by jph
package ch.alpine.surich.ch02.bandits2;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.rate.DefaultLearningRate;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.sca.Chop;
import ch.alpine.tensor.sca.Sign;

class Sarsa_BanditsTest {
  @Test
  void testSimple() {
    BanditsModel banditsModel = new BanditsModel(10);
    BanditsTrain sarsa_Bandits = new BanditsTrain(banditsModel);
    LearningRate learningRate = DefaultLearningRate.of(RealScalar.of(16), RealScalar.of(1.15));
    IO.println("train");
    DiscreteQsa qsa = ActionValueIteration.solve(banditsModel, Chop._04);
    // DiscreteQsa qsa = sarsa_Bandits.train(SarsaType.ORIGINAL, 100, learningRate);
    IO.println("create vs 1");
    DiscreteVs rvs = DiscreteUtils.createVs(banditsModel, sarsa_Bandits.ref);
    IO.println("create vs 2");
    DiscreteVs cvs = DiscreteUtils.createVs(banditsModel, qsa);
    Sign.requirePositive(rvs.value(RealScalar.ZERO));
    Chop.NONE.requireAllZero(cvs.value(RealScalar.ONE));
  }
}
