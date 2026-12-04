// code by jph
package ch.alpine.surich.net.sat;

import java.util.random.RandomGenerator;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Unprotect;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;

record SynData(int l, int v) {
  public Tensor next(RandomGenerator randomGenerator) {
    // v-1 is reserved for "query"
    Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
    Tensor rnd = RandomVariate.of(distribution, randomGenerator, l - 2);
    rnd.append(RealScalar.of(v - 1)); // QUERY
    int index = randomGenerator.nextInt(l - 2);
    rnd.append(rnd.get(index));
    return Unprotect.byRef(rnd, rnd.get(index + 1));
  }
}
