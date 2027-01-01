package winfs;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.AccessDeniedException;
import java.util.ArrayList;
import java.util.List;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.RawLocalFileSystem;
import org.apache.hadoop.fs.permission.FsPermission;

/**
 * Local file system for Spark on Windows without winutils.exe and hadoop.dll.
 * Hadoop needs those two only to set Unix-style permissions and owners, and to check read
 * access before listing a folder. Here the first two do nothing (Windows keeps its own
 * permissions) and listing uses plain Java. Everything else is unchanged.
 * For local development only.
 */
public class WinLocalFileSystem extends LocalFileSystem {
    public WinLocalFileSystem() {
        super(new Raw());
    }

    public static class Raw extends RawLocalFileSystem {
        @Override
        public void setPermission(Path p, FsPermission permission) throws IOException { }

        @Override
        public void setOwner(Path p, String user, String group) throws IOException { }

        @Override
        public FileStatus[] listStatus(Path f) throws IOException {
            File local = pathToFile(f);
            if (!local.exists()) {
                throw new FileNotFoundException("File " + f + " does not exist");
            }
            if (!local.isDirectory()) {
                return new FileStatus[] {getFileStatus(f)};
            }
            String[] names = local.list();
            if (names == null) {
                throw new AccessDeniedException(local.getPath());   // never report it as empty
            }
            List<FileStatus> out = new ArrayList<>(names.length);
            for (String name : names) {
                try {
                    out.add(getFileStatus(new Path(f, new Path(null, null, name))));
                } catch (FileNotFoundException e) {
                    // removed while listing, same handling as Hadoop
                }
            }
            return out.toArray(new FileStatus[0]);
        }
    }
}
