% Test the range-processing modes with deterministic signals.
% Assertions check segmentation, cancellation and correlation without external recordings.
function runRangeModeSelfTest()
    rng(7);                                                          % Reset the random seed for repeatable simulation.
    c0=299792458;
    for Fs=[15.36e6 30.72e6]
        N=round(Fs/30e3); cpLong=88*N/1024; cpShort=72*N/1024;
        nCPI=round(.020*Fs); lagMax=ceil(2*1000*Fs/c0);
        delay=cpLong+10;
        assert(delay<=lagMax);                                       % Reject incompatible inputs or dimensions.
        ref=complex(randn(nCPI+lagMax,1,'single'),randn(nCPI+lagMax,1,'single'));
        echo=[complex(zeros(delay,1,'single'));ref(1:end-delay)];    % Preallocate a zero-filled complex array.
        for mode=1:3
            removeCP=(mode==1); L=lagMax*(mode==3);                  % Select CP removal before correlation.
            maxStored=N+double(~removeCP)*cpLong;                    % Common storage length including trailing padding.
            r=ref(1:nCPI+L); y=echo(1:nCPI+L);
            [R,Y,~,first,nr]=stage3SegmentSymbols(r,y,N,cpLong,cpShort,40,14,maxStored,removeCP,L);
            [~,~,~,~,~,validRows,mask]=stage4MaskAndSelect(R,Y,1,[],false,false,[]);
            [~,~,~,~,~,vExcluded,mExcluded,mBefore]=stage4MaskAndSelect(R,Y,1,[],false,false,3);
            assert(nnz(mExcluded)==384 && numel(vExcluded)==32 && nnz(mBefore)==416);    % Reject incompatible inputs or dimensions.
            assert(~any(mExcluded(:,3)));                            % Reject incompatible inputs or dimensions.
            assert(nnz(mask)==416 && numel(validRows)==32);          % Reject incompatible inputs or dimensions.
            assert(isequal(size(R),[40 14 maxStored]));              % Reject incompatible inputs or dimensions.
            assert(isequal(size(Y),[40 14 maxStored+L]));            % Reject incompatible inputs or dimensions.
            assert(first(1,2)-first(1,1)==N+cpLong+double(removeCP)*(cpShort-cpLong));   % Reject incompatible inputs or dimensions.
            if L>0
                a=reshape(Y(1,1,nr(1,1)+1:nr(1,1)+L),[],1);          % Reshape without changing the order of stored elements.
                b=reshape(Y(1,2,1:L),[],1);                          % Reshape without changing the order of stored elements.
                assert(isequal(a,b),'Surveillance overlap mismatch');
            end
            testMask=false(40,14); testMask(1,1:2)=true;             % Initialize a logical mask with all entries false.
            out=stage6AllSymbolRangeCorrelation(R,Y,Y,first,nr,testMask,Fs,L,lagMax,'none',.5*Fs,false);
            for j=1:2
                nMatch=nr(1,j)-max(0,delay-L);
                rr=double(r(first(1,j):first(1,j)+nMatch-1));        % Convert to double precision for numerical operations.
                expected=sum(abs(rr).^2);
                [~,peak]=max(abs(out.MxCorr(j,:)));                  % Return the largest value and its index along the specified axis.
                assert(peak==delay+1,'Wrong range peak');
                assert(abs(double(out.MxCorr(j,delay+1))-expected)<1e-5*expected, ...    % Reject incompatible inputs or dimensions.
                    'Incorrect matching energy');
            end
            yDirect=2*r;
            [~,YDirect,~,~,~]=stage3SegmentSymbols(r,yDirect,N,cpLong,cpShort,40,14,maxStored,removeCP,L);
            [Yres,~,~,~,~,~,coeff,gate]=stage5CpiWideDirectPathLS( ...
                r,yDirect,YDirect,first,nr,testMask,1,L,true,0,.4);
            assert(gate && abs(coeff-2)<1e-5);                       % Reject incompatible inputs or dimensions.
            for j=1:2
                ee=double(reshape(YDirect(1,j,1:nr(1,j)+L),[],1));   % Reshape without changing the order of stored elements.
                er=double(reshape(Yres(1,j,1:nr(1,j)+L),[],1));      % Reshape without changing the order of stored elements.
                assert(norm(er)/norm(ee)<3e-6,'DPC residual too large');
            end
            active=reshape(mask.',[],1);                             % Reshape without changing the order of stored elements.
            tone=exp(1j*2*pi*125*out.symbolTimes_s);                 % Generate a complex exponential with the specified phase.
            d=stage7AllSymbolDoppler(tone,out.symbolTimes_s,active,32,256,'hann',false);
            [~,peak]=max(abs(d.RangeDopplerTapered));                % Return the largest value and its index along the specified axis.
            assert(d.dopplerHz(peak)==125,'Wrong Doppler peak');
            fprintf('PASS: %.2f MS/s mode %d, delay %d, 416 DL positions.\n',Fs/1e6,mode,delay);
        end
    end
    fprintf('All six synthetic range-mode tests passed.\n');
end
