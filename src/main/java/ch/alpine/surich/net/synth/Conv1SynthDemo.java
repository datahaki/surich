// code by jph
package ch.alpine.surich.net.synth;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.net.lay.ConvolutionLayer;
import ch.alpine.subare.net.lay.NetLayer;
import ch.alpine.subare.net.lay.NetLayers;
import ch.alpine.subare.net.los.SquaredErrorLoss;
import ch.alpine.subare.net.mod.NetModel;
import ch.alpine.subare.net.reg.NoRegularization;
import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.surich.net.BaseNetDemo;
import ch.alpine.surich.net.NetModelData;
import ch.alpine.surich.net.NetTrainComponent;
import ch.alpine.surich.net.NetTrainComponentSupplier;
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
    ConvolutionLayer convolutionLayer = ConvolutionLayer.of(bias, kernelSize, d_in, d_out);
    convolutionLayer.netRegularization = NoRegularization.INSTANCE;
    return convolutionLayer;
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      NetLayer netLayer = create();
      NetLayers.initialize(netLayer, randomGenerator);
      Tensor xdata = RandomVariate.of(NormalDistribution.standard(), randomGenerator, samples, length, d_in);
      Tensor ydata = netLayer.forwardBatch(xdata);
      trainingData = new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      NetLayer netLayer = create();
      NetModel netModel = new NetModel(netLayer, SquaredErrorLoss.INSTANCE);
      return new NetModelData(netModel, trainingData);
    }
  }
}
