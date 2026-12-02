from pathlib import Path
import sys
ROOT=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_loca_ratio_control import compile_cpp
P=Path(__file__).parent
s=(ROOT/'tests/results/rb-blend-support-v1/bridge/ablation.cpp').read_text()
s=s.replace('using namespace libraw_enhanced;','using namespace libraw_enhanced;\nstatic float ya=0.2126f, yb=0.0722f;\nstatic long skipped=0, attempted=0;\nextern "C" void set_coeff(float a,float b){ya=a;yb=b;}\nextern "C" long get_skipped(){return skipped;}\nextern "C" long get_attempted(){return attempted;}')
old='''      pixel[0] = pixel[0] * (1.f - sl) + (pixel[1] * grf) * sl;
      pixel[2] = pixel[2] * (1.f - sl) + (pixel[1] * gbf) * sl;
      pixel[1] = (pixel[0] / grf + pixel[2] / gbf) * 0.5f;'''
new='''      attempted++;
      const double k = double(grf)/double(gbf);
      const double denom = double(ya)*k+double(yb);
      const double L = double(ya)*pixel[0]+double(yb)*pixel[2];
      const double tr=k*L/denom, tb=L/denom;
      if (std::isfinite(k) && std::isfinite(denom) && std::abs(denom)>8.0*std::numeric_limits<double>::epsilon()*(std::abs(double(ya)*k)+std::abs(double(yb))) &&
          std::isfinite(tr) && std::isfinite(tb) && tr>=0 && tb>=0 &&
          std::isfinite(sl) && sl>=0 && sl<=1) {
        pixel[0] = float(pixel[0]*(1.0-double(sl))+tr*double(sl));
        pixel[2] = float(pixel[2]*(1.0-double(sl))+tb*double(sl));
      } else { skipped++; }'''
assert s.count(old)==1;s=s.replace(old,new)
s=s.replace('  ImageBufferFloat b{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};\n  recover_highlights', '  skipped=0; attempted=0;\n  ImageBufferFloat b{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};\n  recover_highlights')
q=P/'axis.cpp';q.write_text(s);compile_cpp(q,P/'axis.dylib')
