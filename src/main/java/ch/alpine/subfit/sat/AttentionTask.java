// code by jph
package ch.alpine.subfit.sat;

import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.OptionalInt;
import java.util.Random;
import java.util.random.RandomGenerator;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.alg.Insert;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.num.Cycles;
import ch.alpine.tensor.num.RandomPermutation;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.red.FirstPosition;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.red.Tally;

enum AttentionTask {
  /** "Find the token following B"
   * What should the model learn?
   * 
   * It needs to identify B, look at the next position, and retrieve that token.
   * 
   * Even though the sequence is long, the answer depends on just two adjacent tokens. */
  NEXT {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Scalar INSERT = RealScalar.of(v - 2);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 2);
      Tensor rnd = RandomVariate.of(distribution, length - 2);
      rnd.append(QUERY);
      int index = randomGenerator.nextInt(length - 2);
      rnd = Insert.of(rnd, INSERT, index);
      return new TrainingEntry(rnd, rnd.Get(index + 1));
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  /** "Find the token immediately before QUERY"
   * What should the model learn?
   * 
   * The answer is always the token immediately before QUERY.
   * 
   * This is a simple positional retrieval task.
   * 
   * You can make it more interesting by inserting a random number of tokens between
   * the target and QUERY. */
  BEFORE {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor rnd = RandomVariate.of(distribution, length - 1);
      rnd.append(QUERY);
      return new TrainingEntry(rnd, rnd.Get(length - 2));
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  /** "Find the matching key-value pair"
   * What should the model learn?
   * 
   * For example:
   * 
   * A 1 F 3 B 2 E 5 C 4 QUERY B
   * 
   * The model needs to:
   * 1. Read the query: B.
   * 2. Search through the sequence for B.
   * 3. Find the value immediately following B.
   * 4. Predict 2.
   * This is called associative recall. */
  FOLLOWING {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      do {
        Tensor rnd = null;
        List<Tensor> list = List.of();
        do {
          rnd = RandomVariate.of(distribution, randomGenerator, length - 2);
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
          rnd.append(QUERY);
          rnd.append(uni);
          return new TrainingEntry(rnd, rnd.Get(index + 1));
        }
      } while (true);
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  /** "Count how many times a token appears"
   * What should the model learn?
   * 
   * For example:
   * 
   * A B C A D B E A F QUERY A
   * 
   * The model needs to:
   * 1. Read the query: A.
   * 2. Look through the entire sequence.
   * 3. Count every occurrence of A.
   * 4. Predict 3.
   * Unlike the previous tasks, the model needs to combine information from
   * several positions. */
  COUNTING {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor rnd = RandomVariate.of(distribution, randomGenerator, length - 2);
      Map<Tensor, Long> map = Tally.of(rnd);
      Scalar uni = RealScalar.of(randomGenerator.nextInt(v - 1));
      long count = map.getOrDefault(uni, 0L);
      rnd.append(QUERY);
      rnd.append(uni);
      return new TrainingEntry(rnd, RealScalar.of(count));
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return length - 1;
    }
  },
  /** "Find the first occurrence of a token"
   * What should the model learn?
   * 
   * Consider:
   * 
   * A B C D A F E QUERY A
   * 
   * The model must:
   * 1. Read the query: A.
   * 2. Find the first occurrence of A.
   * 3. Retrieve the token immediately after it.
   * 4. Predict B.
   * Notice that there are two occurrences of A, but only the first one matters. */
  FIRST_OCCURRENCE {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      do {
        Tensor rnd = RandomVariate.of(distribution, randomGenerator, length - 2);
        // Select a random query token
        Scalar query = rnd.Get(randomGenerator.nextInt(rnd.length()));
        // Find its first occurrence
        OptionalInt optionalInt = FirstPosition.of(rnd, query);
        if (optionalInt.isPresent()) {
          int index = optionalInt.getAsInt();
          if (index < length - 3) {
            Scalar target = rnd.Get(index + 1);
            rnd.append(QUERY);
            rnd.append(query);
            return new TrainingEntry(rnd, target);
          }
        }
      } while (true);
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  /** "Find the maximum number"
   * What should the model learn?
   * 
   * The model must:
   * 1. Examine all numbers.
   * 2. Compare their values.
   * 3. Identify the largest.
   * 4. Predict that number.
   * This is a global sequence-processing task. */
  MAXIMUM {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor rnd = RandomVariate.of(distribution, randomGenerator, length - 1);
      Scalar max = (Scalar) rnd.stream().reduce(Max::of).get();
      rnd.append(QUERY);
      return new TrainingEntry(rnd, max);
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  /** "Find the token associated with a transformation"
   * What should the model learn?
   * 
   * The model needs to understand that the query token determines the output,
   * regardless of the other tokens in the sequence.
   * 
   * For example, whenever the query is C, the answer is D.
   * 
   * This is a simple content-based transformation task. */
  ASSOCIATION {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Random random = new Random(length + v * 31);
      Cycles cycles = RandomPermutation.cycles(v - 1, random);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor rnd = RandomVariate.of(distribution, randomGenerator, length - 2);
      Scalar ori = RandomVariate.of(distribution, randomGenerator);
      rnd.append(QUERY);
      rnd.append(ori);
      return new TrainingEntry(rnd, cycles.replace(ori));
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  /** "Find the value associated with the most frequent token"
   * What should the model learn?
   * 
   * For example:
   * 
   * A B C A D A B A QUERY
   * 
   * The model must:
   * 1. Count the occurrences of each token.
   * 2. Identify the most frequent token (A).
   * 3. Retrieve its associated value (1).
   * 4. Predict 1.
   * This combines counting and associative retrieval. */
  MAX_ASSOC {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Random random = new Random(length + v * 31);
      Cycles cycles = RandomPermutation.cycles(v - 1, random);
      do {
        // v-1 is reserved for "query"
        Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
        Tensor rnd = RandomVariate.of(distribution, randomGenerator, length - 1);
        Map<Scalar, Long> map = Tally.of(Flatten.scalars(rnd));
        Scalar maxKey = null;
        long maxValue = Long.MIN_VALUE;
        int count = 0;
        for (Entry<Scalar, Long> entry : map.entrySet()) {
          long value = entry.getValue();
          if (value > maxValue) {
            maxValue = value;
            maxKey = entry.getKey();
            count = 1;
          } else if (value == maxValue) {
            count++;
          }
        }
        if (count == 1) {
          rnd.append(QUERY);
          return new TrainingEntry(rnd, cycles.replace(maxKey));
        }
      } while (true);
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  DUAL_VALUE_LOOKUP {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(3, length);
      Integers.requireLessThan(2, v);
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      while (true) {
        Tensor rnd = RandomVariate.of(distribution, randomGenerator, length - 2);
        int index = singleKeyIndexIn(rnd, rnd.length() - 2, randomGenerator);
        if (index >= 0) {
          Tensor key = rnd.get(index);
          Scalar target = rnd.Get(index + 2);
          rnd.append(QUERY);
          rnd.append(key);
          return new TrainingEntry(rnd, target);
        }
      }
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  LENGTH_EXTRAPOLATION_RECALL {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(2, length);
      Scalar QUERY = RealScalar.of(v - 1);
      while (true) {
        Tensor rnd = randomPrefix(length, v, randomGenerator, 2);
        int index = singleKeyIndexIn(rnd, rnd.length() - 1, randomGenerator);
        if (index >= 0) {
          Tensor uni = rnd.get(index);
          if (!Last.of(rnd).equals(uni)) {
            rnd.append(QUERY);
            rnd.append(uni);
            return new TrainingEntry(rnd, rnd.Get(index + 1));
          }
        }
      }
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  },
  COMPETING_QUERIES {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(4, length);
      Integers.requireLessThan(1, v);
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      int validPrefixEnd = length - 4;
      while (true) {
        Tensor rnd = RandomVariate.of(distribution, randomGenerator, length - 2);
        List<Tensor> candidates = Tally.of(rnd.stream().limit(validPrefixEnd + 1L)).entrySet().stream() //
            .filter(e -> e.getValue() >= 2L) //
            .map(Map.Entry::getKey) //
            .toList();
        if (!candidates.isEmpty()) {
          Tensor targetKey = candidates.get(randomGenerator.nextInt(candidates.size()));
          for (int i = validPrefixEnd; i >= 0; i--) {
            if (rnd.get(i).equals(targetKey)) {
              Scalar target = rnd.Get(i + 1);
              rnd.append(QUERY);
              rnd.append(targetKey);
              return new TrainingEntry(rnd, target);
            }
          }
        }
      }
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }
  };

  private static Tensor randomPrefix(int length, int v, RandomGenerator randomGenerator, int reservedTail) {
    Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
    return RandomVariate.of(distribution, randomGenerator, length - reservedTail);
  }

  private static int singleKeyIndexIn(Tensor rnd, int searchLimit, RandomGenerator randomGenerator) {
    Map<Tensor, Long> counts = Tally.of(rnd.stream().limit(searchLimit));
    List<Tensor> singles = counts.entrySet().stream() //
        .filter(e -> e.getValue() == 1L) //
        .map(Map.Entry::getKey) //
        .toList();
    if (singles.isEmpty()) {
      return -1;
    }
    Tensor chosen = singles.get(randomGenerator.nextInt(singles.size()));
    return IntStream.range(0, searchLimit) //
        .filter(i -> rnd.get(i).equals(chosen)) //
        .findFirst() //
        .orElse(-1);
  }

  abstract TrainingEntry next(int length, int v, RandomGenerator randomGenerator);

  /** @param length
   * @return index of QUERY in xdata entry */
  abstract int queryIndex(int length);

  /** @param length
   * @param v
   * @return number of possible prediction results {0,1,...,numClasses-1} */
  abstract int numClasses(Integer length, Integer v);

  public final TrainingData next(int length, int v, RandomGenerator randomGenerator, int samples) {
    Tensor xdata = Tensors.reserve(samples);
    Tensor ydata = Tensors.reserve(samples);
    for (int k = 0; k < samples; ++k) {
      TrainingEntry trainingEntry = next(length, v, randomGenerator);
      Integers.requireEquals(trainingEntry.x().length(), length);
      xdata.append(trainingEntry.x());
      ydata.append(trainingEntry.y());
    }
    return new TrainingData(xdata, ydata);
  }
}
