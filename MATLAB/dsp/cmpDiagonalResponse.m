% Model the delay-dependent response of a unit reference echo.
% The resulting observation-by-range matrix weights the sinusoidal atoms in D-CLEAN.
function response=cmpDiagonalResponse(r,ref,o,nfft)
    [ns,nj]=size(r.dlSymbolMask); lag=0:o.rangeMaxLag;               % Read mask dimensions and construct the positive-lag grid.
    response=complex(zeros(ns*nj,numel(lag)));                       % Allocate one measured response for each observation and range lag.

    % Calculate the diagonal response for each eligible observation.
    % The resulting row supplies amplitude and phase variation to the Doppler atom for each range bin.
    for s=1:ns
        for j=1:nj
            if ~r.dlSymbolMask(s,j),continue;end                     % Skip ineligible symbols; their response remains zero.
            i=(s-1)*nj+j; first=r.startIndices(s,j); n=r.refLengths(s,j); ny=n+r.L;      % Map slot and symbol to a chronological row and recover valid lengths.
            x=double(ref(first:first+n-1));                          % Extract the physical reference samples without storage padding.
            if strcmpi(o.waveformPSF,'overlap')
                e=[0;cumsum(abs(x).^2)]; m=max(0,min(n,ny-lag));     % Build prefix energy and bound the overlapping reference length.
                response(i,:)=e(m+1).';                              % Look up the overlap energy for each positive delay.
            else
                [H,X]=cmpRangeTaper(x,nfft,o);                       % Obtain the normalized spectral weights and reference FFT.
                q=ifft(X.*conj(H));                                  % Build the effective tapered reference in the time domain.
                m=(-o.rangeMaxLag:ny-1).'; ix=first+m;               % Construct physical support indices including preceding samples.
                a=complex(zeros(size(m))); good=ix>=1 & ix<=numel(ref);                  % Initialize response products and identify available input samples.
                a(good)=double(ref(ix(good))).*conj(q(mod(m(good),nfft)+1));             % Multiply continuous reference samples by conjugate effective template.
                p=[0;cumsum(a)]; lo=o.rangeMaxLag-lag+1; hi=lo+ny-1; % Build a cumulative product sum and index each lag interval.
                response(i,:)=(p(hi+1)-p(lo)).';                     % Evaluate all delay intervals by subtracting prefix sums.
            end
        end
    end
end
