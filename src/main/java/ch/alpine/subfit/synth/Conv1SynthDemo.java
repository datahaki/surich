// code by jph
package ch.alpine.subfit.synth;

import java.util.function.Supplier;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.lay.cnv.Convolution1DLayer;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.reg.NoRegularization;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class Conv1SynthDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new Conv1SynthComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new Conv1SynthDemo().runStandalone();
  }
}

@ReflectionMarker
class Conv1SynthComponent extends NetTrainComponentSupplier {
  public static final Clip DOMAIN = Clips.absoluteOne();
  public Integer samples = 200;
  public Integer kernelSize = 3;
  public Integer d_in = 2;
  public Integer d_out = 4;
  public Boolean bias = false;
  public Integer length = 6;

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  private NetLayer create() {
    Convolution1DLayer convolutionLayer = Convolution1DLayer.of(bias, kernelSize, d_in, d_out);
    convolutionLayer.netRegularization = NoRegularization.INSTANCE;
    return convolutionLayer;
  }

  class InnerComponent extends NetTrainComponent implements Supplier<TrainingData> {
    final NetLayer creatorNet;

    public InnerComponent() {
      super(seed);
      creatorNet = create();
      NetLayers.initialize(creatorNet, randomGenerator);
    }

    @Override
    public TrainingData get() {
      Tensor xdata = RandomVariate.of(NormalDistribution.standard(), randomGenerator, samples, length, d_in);
      Tensor ydata = creatorNet.forwardBatch(xdata);
      return new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      NetLayer netLayer = create();
      NetModel netModel = new NetModel(netLayer, SquaredErrorLoss.INSTANCE);
      return new NetModelData(netModel, this);
    }
  }
}
