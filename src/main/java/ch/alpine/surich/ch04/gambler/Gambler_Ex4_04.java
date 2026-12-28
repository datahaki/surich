// code by jph
// inspired by Shangtong Zhang
package ch.alpine.surich.ch04.gambler;

import java.io.IOException;
import java.nio.file.Path;

import ch.alpine.extern.HomeDirectory;
import ch.alpine.subare.alg.ValueIteration;
import ch.alpine.subare.pol.Policies;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.io.MathematicaFormat;

enum Gambler_Ex4_04 {
  ;
  static void main() throws IOException {
    Path path = HomeDirectory.Ephemeral.mk_dirs(Gambler_Ex4_04.class.getSimpleName());
    GamblerModel gamblerModel = GamblerModel.createDefault();
    ValueIteration vi = new ValueIteration(gamblerModel);
    Tensor record = Tensors.empty();
    for (int iters = 0; iters < 20; ++iters) {
      vi.step();
      record.append(vi.vs().values());
    }
    Tensor values = Last.of(record);
    // .untilBelow(RealScalar.of(1e-10));
    // System.out.println(values);
    MathematicaFormat.Put.of(path.resolve("ex403_values"), values);
    MathematicaFormat.Put.of(path.resolve("ex403_record"), record);
    PolicyBase policy = PolicyType.GREEDY.bestEquiprobable(gamblerModel, vi.vs(), null);
    Policies.print(policy, gamblerModel.allStates());
    Tensor greedy = Policies.flatten(policy, gamblerModel.allStates());
    MathematicaFormat.Put.of(path.resolve("ex403_greedy"), greedy);
  }
}
