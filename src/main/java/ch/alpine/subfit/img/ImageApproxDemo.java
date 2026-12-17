// code by jph
package ch.alpine.subfit.img;

import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.awt.AwtUtil;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ImagePlot;
import ch.alpine.bridge.math.Meshgrid;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptFourier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.str.SingletonLayer;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Unprotect;
import ch.alpine.tensor.alg.Reverse;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.io.ImageFormat;
import ch.alpine.tensor.itp.Interpolation;
import ch.alpine.tensor.itp.LinearInterpolation;
import ch.alpine.tensor.opt.nd.CoordinateBoundingBox;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class ImageApproxDemo extends BaseNetDemo {
  @ReflectionMarker
  private static class InnerComponentSupplier extends NetTrainComponentSupplier {
    public GrayscaleImage imageName = GrayscaleImage.ma;
    public Integer samples = 60;
    public final OptFourier optFourier = new OptFourier();
    public final OptLinearChain optLinearChain = new OptLinearChain();

    @Override
    public NetTrainComponent get() {
      return new InnerComponent();
    }

    class InnerComponent extends NetTrainComponent {
      final TrainingData trainingData;
      final Tensor image;
      final Dimension dimension;
      final CoordinateBoundingBox networkDomain;
      final Meshgrid meshgrid;

      public InnerComponent() {
        super(seed);
        image = imageName.load_unitize();
        dimension = new Dimension(Unprotect.dimension1(image), image.length());
        Interpolation interpolation = LinearInterpolation.of(Transpose.of(Reverse.of(image)));
        {
          Scalar redux = RealScalar.of((double) Math.max(dimension.width, dimension.height));
          // for example [0, 1] x [0, 0.75]
          networkDomain = CoordinateBoundingBox.of( //
              Clips.positive(RealScalar.of(dimension.width).divide(redux)), //
              Clips.positive(RealScalar.of(dimension.height).divide(redux)));
        }
        Scalar redux = RealScalar.of((double) Math.max(dimension.width - 1, dimension.height - 1));
        notes.add("network domain: ");
        notes.add(networkDomain);
        meshgrid = Meshgrid.of(networkDomain, AwtUtil.aspect(samples, dimension.width, dimension.height));
        notes.add("w x h = " + meshgrid.width() + " x " + meshgrid.height());
        Tensor px = meshgrid.px_incr();
        Tensor py = meshgrid.py_decr();
        Tensor xdata = Tensors.reserve(samples * samples);
        Tensor ydata = Tensors.reserve(samples * samples);
        for (Tensor x : px)
          for (Tensor y : py) {
            Tensor p = Tensors.byRef(x, y);
            xdata.append(p);
            Tensor pixel = p.multiply(redux);
            ydata.append(interpolation.get(pixel));
          }
        trainingData = new TrainingData(xdata, ydata);
      }

      @Override
      public NetModelData createNetModelData() {
        NetLayer enhanceLayer = optFourier.create(2);
        NetLayer netLayer = NetChain.join( //
            enhanceLayer, //
            optLinearChain.create(optFourier.d_out(), 1), SingletonLayer.VectorToScalar);
        return new NetModelData(new NetModel(netLayer, SquaredErrorLoss.INSTANCE), () -> trainingData);
      }

      @Override
      protected void paintComponent(Graphics graphics, NetModel netModel) {
        NetLayer netLayer = netModel.netLayer();
        List<Rectangle> list = rectangles(2);
        {
          Show show = new Show("original");
          show.add(ImagePlot.of(ImageFormat.of(image.multiply(GrayscaleImage.xFF))));
          show.render_autoIndent(graphics, list.get(0));
        }
        {
          Show show = new Show("approximation");
          Tensor image2 = Meshgrid.of(networkDomain, dimension).image(true, netLayer::forward);
          show.add(ImagePlot.of(ImageFormat.of(image2.multiply(GrayscaleImage.xFF)
          // .maps(Clips.positive(ImageName.xFF))
          )));
          // show.add(ListPlot.of(trainingData.xdata()));
          show.render_autoIndent(graphics, list.get(1));
        }
      };
    }
  }

  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new InnerComponentSupplier();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new ImageApproxDemo().runStandalone();
  }
}
