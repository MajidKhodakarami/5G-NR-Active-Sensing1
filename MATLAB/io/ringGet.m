% Read a retained absolute sample interval from circular storage.
% PSS searches and CPI extraction use the same one-based sample coordinates.
function x=ringGet(ring,startAbs,nSamples,totalRead,capacity)
    assert(nSamples>0 && nSamples<=capacity,'Ring request too large');
    assert(startAbs>=max(1,totalRead-capacity+1) && ...              % Reject incompatible inputs or dimensions.
        startAbs+nSamples-1<=totalRead, ...
        'Requested CPI/PSS samples were overwritten or not yet received');
    startIx=mod(startAbs-1,capacity)+1;                              % Convert a one-based absolute sample to a one-based ring index.
    nHead=min(nSamples,capacity-startIx+1);                          % Number of samples available before the ring wraps.
    x=complex(zeros(nSamples,1,'single'));                           % Preallocate a zero-filled complex array.
    x(1:nHead)=ring(startIx:startIx+nHead-1);                        % Copy the retained segment up to the physical end of storage.
    if nHead<nSamples
        x(nHead+1:end)=ring(1:nSamples-nHead);                       % Copy any remaining samples from the start of the circular buffer.
    end
end
