% Release both recording file handles.
% The cleanup callback invokes this function on normal or exceptional exit.
function closeDualFiles(f0,f1)
    if f0>=0,fclose(f0);end                                          % Close the reference stream if its handle is valid.
    if f1>=0,fclose(f1);end                                          % Close the surveillance stream if its handle is valid.
end
