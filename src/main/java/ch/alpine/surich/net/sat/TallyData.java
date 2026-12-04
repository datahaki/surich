// code by jph
package ch.alpine.surich.net.sat;

import java.util.Map;
import java.util.random.RandomGenerator;

import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.red.Tally;

record TallyData(int l, int v) {
  public TrainingData next(RandomGenerator randomGenerator, int samples) {
    Tensor xdata = Tensors.reserve(samples);
    Tensor ydata = Tensors.reserve(samples);
    // v-1 is reserved for "query"
    Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
    for (int k = 0; k < samples; ++k) {
      Tensor rnd = RandomVariate.of(distribution, randomGenerator, l - 2);
      Map<Tensor, Long> map = Tally.of(rnd);
      Scalar uni = RealScalar.of(randomGenerator.nextInt(v - 1));
      long count = map.getOrDefault(uni, 0L);
      rnd.append(RealScalar.of(v - 1));
      rnd.append(uni);
      xdata.append(rnd);
      ydata.append(RealScalar.of(count));
    }
    return new TrainingData(xdata, ydata);
  }
}
