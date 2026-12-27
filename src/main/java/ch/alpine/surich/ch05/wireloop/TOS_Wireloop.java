// code by jph
package ch.alpine.surich.ch05.wireloop;

import java.time.Duration;

import ch.alpine.bridge.awt.AwtUtil;
import ch.alpine.bridge.io.ani.ImageIconRecorder;
import ch.alpine.subare.mod.RewardInterface;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.DefaultLearningRate;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.td.SarsaType;
import ch.alpine.subare.td.TrueOnlineSarsa;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.ExactFeatureMapper;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.util.FeatureWeight;
import ch.alpine.subare.util.Infoline;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.FeatureMapper;
import ch.alpine.surich.util.gfx.StateRasters;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.qty.Timing;

enum TOS_Wireloop {
  ;
  private static final Scalar LAMBDA = RealScalar.of(0.3);

  static void run(SarsaType sarsaType) throws Exception {
    String name = "wire4";
    System.out.println(sarsaType);
    RewardInterface wireloopReward = Wireloops.freeSteps();
    wireloopReward = Wireloops.constantCost();
    Wireloop wireloop = WireloopHelper.create(name, Wireloops::id_x, wireloopReward);
    // Gambler gambler = new Gambler(20, RealScalar.of(.4));
    final DiscreteQsa ref = WireloopHelper.getOptimalQsa(wireloop);
    FeatureMapper mapper = ExactFeatureMapper.of(wireloop);
    FeatureWeight w = new FeatureWeight(mapper);
    // Tensor epsilon = Subdivide.of(.2, .01, batches); // used in egreedy
    // DiscreteQsa qsa = DiscreteQsa.build(gridworld);
    LearningRate learningRate = DefaultLearningRate.of(RealScalar.of(3), RealScalar.of(0.81));
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(wireloop, DiscreteQsa.build(wireloop), sac);
    // LearningRate learningRate = ConstantLearningRate.of(RealScalar.of(0.3), false); // the case without warmStart
    TrueOnlineSarsa trueOnlineSarsa = sarsaType.trueOnline(wireloop, LAMBDA, mapper, learningRate, w, sac, policy);
    final String algo = sarsaType.name().toLowerCase();
    Timing timing = Timing.started();
    ImageIconRecorder imageIconRecorder = ImageIconRecorder.loop(Duration.ofMillis(250));
    for (int batch = 0; batch < 20; ++batch) {
      // System.out.println("batch " + batch);
      policy.setQsa(trueOnlineSarsa.qsaInterface());
      ExploringStarts.batch(wireloop, policy, trueOnlineSarsa);
      // DiscreteQsa toQsa = trueOnlineSarsa.getQsa();
      // XYtoSarsa.append(Tensors.vector(RealScalar.of(index).number(), errorAnalysis.getError(monteCarloInterface, optimalQsa, toQsa).number()));
      DiscreteQsa qsa = trueOnlineSarsa.qsa();
      Infoline infoline = Infoline.of(wireloop, ref, qsa);
      imageIconRecorder.write(StateRasters.qsaLossRef(new WireloopRaster(wireloop), qsa, ref));
      if (infoline.isLossfree()) {
        break;
      }
    }
    System.out.println("Time for TrueOnlineSarsa: " + timing.seconds() + "s");
    AwtUtil.iconAsLabel(imageIconRecorder.getIconImage());
  }

  static void main() throws Exception {
    for (SarsaType sarsaType : SarsaType.values())
      run(sarsaType);
  }
}
