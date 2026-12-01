% Test the Doppler comparison algorithms on synthetic grids.
% Check the column FFT against the direct Fourier sum and validate detector behavior.
function runComparisonSelfTest()
    rng(19); n=64;lag=11;N=2^nextpow2(n+lag);                        % Reset the random seed for repeatable simulation.
    x=randn(n,1)+1j*randn(n,1);y=[zeros(lag,1);x(1:end-lag)];        % Preallocate a zero-filled array of the required size.
    c=ifft(fft(y,N).*conj(fft(x,N)));                                % Inverse FFT converts the spectral product to delay samples.
    expected=sum(abs(x(1:end-lag)).^2);
    assert(abs(c(lag+1)-expected)<1e-10*expected,'CAF positive-delay convention failed');
    nj=14;nd=256;f=((0:nd-1)-nd/2)'*2000/nd;
    t=(0:559)'/28000;w=ones(560,1);w(100:140)=0;
    x=exp(1j*2*pi*125*t);d=exp(1j*2*pi*t*f.')'*(w.*x);               % Generate a complex exponential with the specified phase.
    a=cmpUniformFFT(x,w,t,nd,nj,f);
    assert(norm(a-d)/norm(d)<1e-10,'Uniform FFT reference grid mismatch');
    for Fs=[15.36e6 30.72e6]
        N=round(Fs/30e3); cp=[88 repmat(72,1,13)]*(N/1024);
        len=N+cp; starts=[0 cumsum(len(1:end-1))];                   % Form cumulative sums for efficient interval evaluation.
        for removeCP=[false true]
            tau=(starts+double(removeCP)*cp+(len-double(removeCP)*cp-1)/2)/Fs;
            T=(0:39).'*0.5e-3+tau;
            ti=reshape(T.',[],1);                                    % Reshape without changing the order of stored elements.
            mask=repmat([true(7,14);true(1,6) false(1,8);false(2,14)],4,1);              % Initialize a logical mask with all entries false.
            for extraMask=[false true]
                q=mask;
                if extraMask,q(:,3)=false;q(1,:)=false;end
                active=reshape(q.',[],1);                            % Reshape without changing the order of stored elements.
                w=double(active).*(0.5-0.5*cos(2*pi*(ti-ti(1))/(ti(end)-ti(1))));        % Convert to double precision for numerical operations.
                w=w*32/sum(w);
                X=w.*(randn(560,7)+1j*randn(560,7));
                direct=exp(-1j*2*pi*f*ti.')*X;                       % Generate a complex exponential with the specified phase.
                fast=radarColumnFFT(X,ti,f);
                err=norm(fast-direct,'fro')/max(norm(direct,'fro'),eps);
                fprintf('Column FFT: Fs %.2f MS/s, removeCP %d, extraMask %d, relative error %.3g\n', ...
                    Fs/1e6,removeCP,extraMask,err);
                assert(err<1e-12,'Column FFT numerical equivalence test failed');
                grid=permute(reshape(X,14,40,[]),[2 1 3]);           % Reshape and reorder axes to match the required grid.
                assert(norm(radarColumnFFT(grid,ti,f)-direct,'fro')/norm(direct,'fro')<1e-12, ...
                    'Native grid FFT equivalence failed');
            end
        end
    end
    p=ones(50,60);p(25,30)=1000;[det,valid]=cmpCACFAR(p,[2 2],[4 4],1e-4,0.5);
    assert(det(25,30)&&valid(25,30)&&nnz(det)==1,'CA-CFAR deterministic test failed');
    fprintf('PASS: benchmark CAF lag, uniform FFT, column FFT, CA-CFAR algebra tests.\n');
end

% Compute the uniformly sampled FFT test reference.
% The numerical self-test uses this result as an independent comparison.
function A=cmpUniformFFT(C,w,t,nd,nj,f)
    n=nd*nj; assert(n>=size(C,1),'Uniform FFT would truncate CPI');
    Z=fftshift(fft(w.*double(C),n,1),1);                             % Center the FFT output on zero frequency.
    k=n/2+1+((0:nd-1)-floor(nd/2));
    A=Z(k,:).*exp(-1j*2*pi*f(:)*t(1));                               % Generate a complex exponential with the specified phase.
end
