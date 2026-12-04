// code by jph
package ch.alpine.surich.net.sat;

import java.util.List;
import java.util.Map;
import java.util.random.RandomGenerator;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.red.Tally;

record FollowerData(int l, int v) {
  public TrainingData next(RandomGenerator randomGenerator, int samples) {
    Tensor xdata = Tensors.reserve(samples);
    Tensor ydata = Tensors.reserve(samples);
    // v-1 is reserved for "query"
    Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
    for (int k = 0; k < samples; ++k)
      do {
        Tensor rnd = null;
        List<Tensor> list = List.of();
        do {
          rnd = RandomVariate.of(distribution, randomGenerator, l - 2);
          Map<Tensor, Long> map = Tally.of(rnd.stream().limit(rnd.length() - 1));
          list = map.entrySet().stream() //
              .filter(e -> e.getValue().equals(1L)) //
              .map(e -> e.getKey()) //
              .collect(Collectors.toList());
        } while (list.isEmpty());
        Tensor single = list.get(randomGenerator.nextInt(list.size()));
        Tensor ulp = rnd;
        int index = IntStream.range(0, rnd.length() - 1) //
            .filter(i -> ulp.Get(i).equals(single)) //
            .findFirst() //
            .getAsInt();
        Tensor uni = rnd.get(index);
        if (!Last.of(rnd).equals(uni)) {
          rnd.append(RealScalar.of(v - 1)); // QUERY
          rnd.append(uni);
          xdata.append(rnd);
          ydata.append(rnd.get(index + 1));
          break;
        }
      } while (true);
    return new TrainingData(xdata, ydata);
  }
}
