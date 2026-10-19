import SearchBar from "../components/SearchBar";
import ResultList from "../components/ResultList";
import VideoPlayer from "../components/VideoPlayer";
import UploadForm from "../components/UploadForm";

export default function SearchPage() {
  return (
    <main>
      <h1>Lecture Search</h1>
      <UploadForm />
      <SearchBar />
      <VideoPlayer />
      <ResultList />
    </main>
  );
}
